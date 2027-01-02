//! The last requested fixed frame, with one independent centre ray per
//! contributing lamp. Preserve raw slots so the existing capture's exact
//! roster and rank mapping remain the source of identity.
use super::{LIMIT, half_pixel};
use crate::sky::GpuLight;
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use wgpu::{BindGroup, Buffer, ComputePipeline, TextureView, util::DeviceExt};

pub(crate) fn shader() -> &'static str {
    crate::wgsl!("source.wgsl")
}
const STRIDE: usize = 16 * (5 + LIMIT);

pub(crate) fn bytes(count: usize) -> usize {
    STRIDE * count
}

pub(crate) fn encode(
    device: &wgpu::Device,
    enc: &mut wgpu::CommandEncoder,
    pipe: &ComputePipeline,
    scene: &BindGroup,
    frame: &BindGroup,
    raw: &TextureView,
    filtered: &TextureView,
    pixels: &[[u32; 2]],
    dst: &Buffer,
    offset: u64,
) {
    if pixels.is_empty() {
        return;
    }
    let mut init = vec![0u8; bytes(pixels.len())];
    for (hp, row) in pixels.iter().zip(init.chunks_exact_mut(STRIDE)) {
        row[..8].copy_from_slice(bytemuck::bytes_of(hp));
    }
    let records = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("shot-lamp-sources"),
        contents: &init,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    });
    let taps = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("shot-lamp-sources"),
        layout: &pipe.get_bind_group_layout(2),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(raw),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(filtered),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: records.as_entire_binding(),
            },
        ],
    });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("shot-lamp-sources"),
            timestamp_writes: crate::pass_stamps::stamp("shot-lamp-sources").compute(),
        });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, scene, &[]);
        pass.set_bind_group(1, frame, &[]);
        pass.set_bind_group(2, &taps, &[]);
        pass.dispatch_workgroups(LIMIT as u32 / 64, pixels.len() as u32, 1);
    }
    enc.copy_buffer_to_buffer(&records, 0, dst, offset, records.size());
}

pub(super) fn pixels(uv: &[[f32; 2]], size: [u32; 4]) -> Vec<[u32; 2]> {
    uv.iter().map(|p| half_pixel(*p, size)).collect()
}

// Match the half-float in restir_shade_ratio. A moving blocker must
// preserve the exponent of a small positive contribution.
pub(super) const MOVER_ENCODING: &str = "signed";

pub(super) fn history_share(alpha: f32) -> Result<f32> {
    ensure!(
        (-1.0..=1.0).contains(&alpha) || alpha == 2.0,
        "invalid DI history share"
    );
    Ok(if alpha == 2.0 { 0.0 } else { alpha.abs() })
}

pub(crate) fn report(
    data: &[u8],
    frame: u64,
    pixels: &[[u32; 2]],
    rows: &[GpuLight],
    history: bool,
) -> Result<Value> {
    ensure!(data.len() == bytes(pixels.len()), "DI source probe size");
    if pixels.is_empty() {
        return Ok(json!({"state":"unavailable","reason":"no_requested_coordinates"}));
    }
    let mut samples = Vec::with_capacity(pixels.len());
    for (xy, record) in pixels.iter().zip(data.chunks_exact(STRIDE)) {
        let [x, y, state, count] = bytemuck::pod_read_unaligned::<[u32; 4]>(&record[..16]);
        ensure!(
            [x, y] == *xy && matches!(state, 1 | 2),
            "missing or misplaced DI source probe"
        );
        ensure!(
            count as usize <= rows.len(),
            "DI source range exceeds roster"
        );
        let fields = bytemuck::pod_collect_to_vec::<_, [f32; 4]>(&record[16..]);
        ensure!(
            fields.iter().flatten().all(|f| f.is_finite()),
            "non-finite DI source probe"
        );
        let mut free = [0f64; 3];
        let mut traced = [0f64; 3];
        let mut sources = Vec::new();
        for (slot, lamp) in fields[4..].iter().enumerate() {
            if *lamp == [0.; 4] {
                continue;
            }
            ensure!(
                state == 2
                    && slot < count as usize
                    && (lamp[3] == 1. || lamp[3] == 2.)
                    && lamp[..3].iter().all(|v| *v >= 0.)
                    && lamp[..3].iter().any(|v| *v > 0.),
                "invalid DI source or visibility"
            );
            let visible = lamp[3] == 2.;
            for c in 0..3 {
                free[c] += f64::from(lamp[c]);
                if visible {
                    traced[c] += f64::from(lamp[c]);
                }
            }
            let li = &rows[slot];
            sources.push(json!({"raw_slot":slot,"kind":li.kind,"position":li.pos,
                "unshadowed_rgb":lamp[..3],"centre_visible":visible}));
        }
        let mut entry = json!({"half_xy":xy, "full_xy":[2*x,2*y], "evaluated_slots":count,
            "prefilter_rgba":fields[2], "filtered_rgba":fields[3]});
        if state == 1 {
            entry["state"] = json!("no_primary_receiver");
        } else {
            entry["state"] = json!("measured");
            entry["world"] = json!(fields[0][..3]);
            entry["normal"] = json!(fields[1][..3]);
            entry["unshadowed_rgb"] = json!(free);
            entry["centre_visible_rgb"] = json!(traced);
            entry["sources"] = json!(sources);
            if history {
                entry["current_share"] = json!(history_share(fields[2][3])?);
            }
        }
        samples.push(entry);
    }
    let mut result = json!({"state":"measured", "scene_frame":frame, "roster_slots":rows.len(), "samples":samples,
        "prefilter":if history { "unshadowed_rgb_and_encoded_share" } else { "shaded_rgb" },
        "scope":"Final half-resolution receivers in renderer units. Independent physical-head centre rays exclude tube jitter, spatial reuse and history. Composite samples use the corresponding even full pixels."});
    if history {
        result["mover_encoding"] = json!(MOVER_ENCODING);
    }
    Ok(result)
}

#[cfg(test)]
mod tests;
