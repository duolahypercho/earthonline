//! Read existing receiver depths only after the winning capture has submitted.
//! A depth reports a supported receiver. It says nothing about which ray hit
//! a card, or how much of the filtered result survived the composite.
use super::{GpuContext, Renderer, Result, Value, ensure, json};

fn grid(bytes: &[u8], stride: usize, pitch: usize, w: usize, h: usize) -> Result<Value> {
    ensure!(w > 0 && h > 0 && pitch >= w * stride && bytes.len() == pitch * h, "invalid depth grid");
    let (nx, ny) = (w.min(32), h.min(18));
    let mut tiles = vec![(0usize, 0usize); nx * ny];
    let mut total = 0usize;
    for (y, row) in bytes.chunks_exact(pitch).enumerate() {
        for (x, pixel) in row.chunks_exact(stride).take(w).enumerate() {
            // RG32F directional GI stores an angular ratio in lane one.
            let z = f32::from_le_bytes(pixel[..4].try_into().unwrap());
            ensure!(z.is_finite(), "non-finite receiver depth at {x}, {y}");
            let (valid, samples) = &mut tiles[y * ny / h * nx + x * nx / w];
            *samples += 1;
            if z >= 0. {
                *valid += 1;
                total += 1;
            }
        }
    }
    let rows: Vec<String> = tiles.chunks_exact(nx).map(|row| row.iter().map(|&(seen, n)| {
        match seen {
            0 => '.',
            x if x == n => '#',
            x if 2 * x >= n => '+',
            _ => '-',
        }
    }).collect()).collect();
    Ok(json!({"size":[w,h], "valid":total, "no_result":w*h-total, "rows":rows}))
}

fn read(ctx: &GpuContext, depth: &wgpu::Texture, active: Option<(u32, u32)>) -> Result<Value> {
    let stride = match depth.format() {
        wgpu::TextureFormat::R32Float => 4,
        wgpu::TextureFormat::Rg32Float => 8,
        format => anyhow::bail!("unexpected receiver format {format:?}"),
    };
    let mut size = depth.size();
    if let Some((w, h)) = active {
        size.width = size.width.min((w / 2).max(1));
        size.height = size.height.min((h / 2).max(1));
    }
    let pitch = (stride * size.width).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let dst = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("saved Lumen receiver depths"), size: u64::from(pitch) * u64::from(size.height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(depth.as_image_copy(), wgpu::TexelCopyBufferInfo {
        buffer: &dst, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(pitch), rows_per_image: None },
    }, size);
    ctx.queue.submit([enc.finish()]);
    grid(&crate::read_mapped(ctx, &dst)?, stride as usize, pitch as usize, size.width as usize, size.height as usize)
}

pub(super) fn report(ctx: &GpuContext, renderer: &Renderer, frame: &Value) -> Result<Value> {
    let passes = &frame["draw_submissions"]["passes"];
    let active = renderer.look.drs_active().then(|| renderer.drs_active_size());
    let sample = |views: Option<(wgpu::TextureView, wgpu::TextureView)>| {
        views.map(|(_, depth)| read(ctx, depth.texture(), active)).transpose()
    };
    // Candidate::read already verified the GI trace and card generation.
    // Never open a reflection target left by another view or earlier frame.
    let gi = sample(renderer.rt_gi().and_then(|p| p.result_views()))?;
    let reflections = if passes["rt_reflection_trace"]["status"] == "submitted" {
        sample(renderer.rt_reflect().and_then(|p| p.result_views()))?
    } else { None };
    let cards = &frame["surface_cache"];
    let counts = &cards["counters"];
    let directional = &cards["radiance_cache"];
    Ok(json!({
        "shot_frame":frame["shot_frame"], "gi":gi, "reflections":reflections,
        "legend":". none, - under half, + at least half, # all. Top row first.",
        "trace_submissions": {
            "screen_gi":passes["screen_trace_gi"]["status"],
            "screen_reflections":passes["screen_trace_reflections"]["status"],
            "ray_gi":frame["gi_trace"], "ray_reflections":passes["rt_reflection_trace"]["status"],
            "ray_glass":passes["rt_glass_trace"]["status"]
        },
        "card_generation":cards["generation"], "page_activity":cards["lifecycle"]["visibility"],
        "awaiting_sync":cards["lifecycle"]["awaiting_sync"],
        "unsupported_card_hits":counts["unsupported"], "unregistered_card_hits":counts["unregistered"],
        "coverage_rejections":counts["no_coverage_reason"],
        "stale_motion_rejections":directional["reject"]["stale_motion"],
        "expired_probes":directional["revalidation"]["expired_probes"],
        "scope":"Half-resolution depth support before compositing. Skipped texels include sky. Card and probe diagnostics are frame totals."
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::util::{DeviceExt, TextureDataOrder};

    #[test]
    fn lumen_evidence_coverage_counts_only_valid_depth() {
        let depths = [1f32, -1., 1., 1., 1., -1., -1., -1.];
        let mut values = vec![-1.; 128];
        values[..8].copy_from_slice(&depths);
        let map = grid(bytemuck::cast_slice(&values), 4, 512, 128, 1).unwrap();
        assert_eq!(map["valid"], 4);
        assert_eq!(map["rows"][0], format!("+-{}", ".".repeat(30)));
        values[5] = f32::NAN;
        assert!(grid(bytemuck::cast_slice(&values), 4, 512, 128, 1).is_err());
    }

    #[test]
    fn lumen_evidence_receiver_grid_ignores_inactive_texels_gpu() {
        let options = crate::GpuOptions::default();
        let Ok(ctx) = GpuContext::new(GpuContext::create_instance(&options), None, options) else {
            eprintln!("no GPU adapter for Lumen receiver maps");
            return;
        };
        for format in [wgpu::TextureFormat::R32Float, wgpu::TextureFormat::Rg32Float] {
            let mut data = vec![];
            for z in [1f32, -1., 0., 5., -1., 3., -1., 7., 9., 9., 9., 9.] {
                data.push(z);
                if format == wgpu::TextureFormat::Rg32Float { data.push(1.); }
            }
            let depth = ctx.device.create_texture_with_data(&ctx.queue, &wgpu::TextureDescriptor {
                label: None, size: wgpu::Extent3d { width: 4, height: 3, depth_or_array_layers: 1 },
                format, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
                usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
            }, TextureDataOrder::LayerMajor, bytemuck::cast_slice(&data));
            let before = read(&ctx, &depth, None).unwrap();
            let map = read(&ctx, &depth, Some((7, 5))).unwrap();
            assert_eq!(map["rows"], json!(["#.#", ".#."]));
            assert_eq!(map["valid"], 3);
            assert_eq!(map["no_result"], 3);
            assert_eq!(before, read(&ctx, &depth, None).unwrap());
            eprintln!("{format:?} active receiver map {map}");
        }
    }
}
