//! Optional readback of the light field producer. A positive weight does
//! not guarantee the following frame's depth reprojection will accept it.
use crate::{GpuContext, Renderer, ambient_bake::f16_value};
use anyhow::{Result, ensure};
use serde_json::{Value, json};

pub(super) const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;

pub(super) fn enabled() -> bool {
    std::env::var("EO_LIGHT_FIELD_EVIDENCE").as_deref() == Ok("1")
}

pub(super) fn shader_source() -> String {
    super::shader_source().replace("// lf-proof: ", "")
}

pub(super) struct Targets {
    pub view: wgpu::TextureView,
    active: [u32; 4],
    pitch: u32,
    support_bytes: u64,
    staging: std::sync::OnceLock<wgpu::Buffer>,
}

impl Targets {
    pub fn new(device: &wgpu::Device, (width, height): (u32, u32), support: bool) -> Self {
        let view = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("light-field-evidence"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        }).create_view(&Default::default());
        let pitch = (8 * width).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        Self { view, pitch, active: [0; 4], support_bytes: if support { super::support::BYTES } else { 0 }, staging: Default::default() }
    }

    fn plane(&self) -> u64 {
        u64::from(self.pitch) * u64::from(self.view.texture().height())
    }

    fn buffer(&self, device: &wgpu::Device) -> &wgpu::Buffer {
        self.staging.get_or_init(|| device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light-field-evidence"),
            size: 4 * self.plane() + self.support_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        }))
    }

    // Fixed allocation and pitch across DRS changes. Copy only the active
    // rectangle. The last plane has twice the bytes per pixel (rgba32f).
    fn copy(&self, device: &wgpu::Device, enc: &mut wgpu::CommandEncoder, texture: &wgpu::Texture, index: u64) {
        enc.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo {
            buffer: self.buffer(device),
            layout: wgpu::TexelCopyBufferLayout {
                offset: index * self.plane(),
                bytes_per_row: Some(if index == 2 { 2 * self.pitch } else { self.pitch }),
                rows_per_image: None,
            },
        }, wgpu::Extent3d { width: self.active[0], height: self.active[1], depth_or_array_layers: 1 });
    }

    /// Contact overwrites the AO target. Preserve only this one plane on
    /// candidate frames when that fold is present.
    pub fn candidate(&mut self, device: &wgpu::Device, enc: &mut wgpu::CommandEncoder, dst: &wgpu::Texture, active: [u32; 4], contact: bool) {
        self.active = active;
        if contact {
            self.copy(device, enc, dst, 1);
        }
    }
}

impl Renderer {
    /// Arm just the next draw when it could supply the saved shot.
    pub fn prepare_light_field_candidate(&self) {
        if let Some(field) = self.light_field.as_ref().filter(|f| f.record) {
            let mut state = field.state.lock().unwrap();
            state.candidate_contact = Some(self.rt_contact.is_some());
            state.support_uv = field.support.as_ref().map(|_| {
                self.light_samples.get().map_or_else(Vec::new, |s| s.sample_coordinates().to_vec())
            });
            state.support_winner = None;
            state.skipped = Some("awaiting_draw");
        }
    }

    /// Read once after the selected draw is submitted, before another draw.
    /// Empty coordinates still report counts across the active AO target.
    pub fn light_field_evidence(&self, ctx: &GpuContext, uv: &[[f32; 2]]) -> Result<Option<Value>> {
        let Some(field) = &self.light_field else {
            return Ok(enabled().then(|| json!({"status":"no_light_field"})));
        };
        if !field.record {
            return Ok(None);
        }
        let state = field.state.lock().unwrap();
        let mut report = json!({
            "status":state.skipped.unwrap_or("recorded"), "feed_share":field.share,
            "feed_dispatches":state.frames, "receiver_guard":field.receiver_guard,
            "posed_visibility":state.skipped.is_none() && state.posed_visibility_used,
            "pose_coverage":state.skipped.is_none() && state.pose_coverage_used,
            "forward_phase_correct":self.look.compiled_features().lf_phase_correct_active(),
            "lumen_cache":self.radiance_cache().is_some_and(|cache| cache.lumen_radiance_cache_active()),
        });
        if let Some(reason) = field.support_unavailable {
            report["support_unavailable"] = json!(reason);
        }
        if state.skipped.is_none() {
            let targets = state.evidence.as_ref().expect("recorded light field");
            let texture = targets.view.texture();
            let [width, height, depth_width, depth_height] = targets.active;
            let ((_, ao, src, _), _) = state.frame_bg.as_ref().expect("recorded light field bindings");
            let frame = self.rc_frame.load(std::sync::atomic::Ordering::Relaxed).wrapping_sub(1);
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            targets.copy(&ctx.device, &mut enc, src, 0);
            if self.rt_contact.is_none() {
                targets.copy(&ctx.device, &mut enc, ao, 1);
            }
            targets.copy(&ctx.device, &mut enc, texture, 2);
            if let Some(support) = &field.support {
                ensure!(state.support_winner.is_some(), "missing LF support frame");
                enc.copy_buffer_to_buffer(&support.output, 0, targets.buffer(&ctx.device), 4 * targets.plane(), super::support::BYTES);
            }
            ctx.queue.submit([enc.finish()]);
            let buffer = targets.buffer(&ctx.device);
            let data = crate::read_mapped(ctx, buffer)?;
            let (planes, support_data) = data.split_at((4 * targets.plane()) as usize);
            report["producer"] = summarize(planes, targets.pitch as usize, [width, height], frame, uv)?;
            if let Some(samples) = &state.support_winner {
                let provenance = samples.report(support_data, frame, uv, &report["producer"])?;
                report["producer"]["support"] = provenance;
                report["support_winner_copy_bytes"] = json!(super::support::BYTES);
            }
            report["producer"]["depth_size"] = json!([depth_width, depth_height]);
            report["producer"]["allocation"] = json!([texture.width(), texture.height()]);
            let pixels = u64::from(width) * u64::from(height);
            report["candidate_copy_bytes"] = json!(if self.rt_contact.is_some() { 8 * pixels } else { 0 });
            report["winner_copy_bytes"] = json!(if self.rt_contact.is_some() { 24 * pixels } else { 32 * pixels });
            report["diagnostic_bytes"] = json!(buffer.size() + 16 * texture.width() as u64 * texture.height() as u64 + field.support.as_ref().map_or(0, |s| s.bytes()));
        }
        Ok(Some(report))
    }
}

fn summarize(data: &[u8], pitch: usize, size: [u32; 2], frame: u32, uv: &[[f32; 2]]) -> Result<Value> {
    let plane = data.len() / 4;
    let stamp = (1 + (frame & 0xffffff)) as f32;
    let read = |x: u32, y: u32| {
        let i = y as usize * pitch + x as usize * 8;
        let ao = |start: usize| [0, 2, 4, 6].map(|c| {
            let b = start + c;
            f16_value(u16::from_le_bytes([data[b], data[b + 1]]))
        });
        let info = [0, 4, 8, 12].map(|c| {
            let b = 2 * (plane + i) + c;
            f32::from_le_bytes(data[b..b+4].try_into().unwrap())
        });
        (info, ao(i), ao(plane + i))
    };
    let mut sky = 0;
    let mut accepted = 0;
    let mut changed = 0;
    let mut zero_confidence = 0;
    let mut confidence_sum = 0.;
    let mut weight_sum = 0.;
    let mut delta = [0f64; 4];
    for y in 0..size[1] {
        for x in 0..size[0] {
            let ([depth, confidence, weight, tag], before, after) = read(x, y);
            ensure!(tag == stamp, "missing or stale light field at {x},{y}, expected cache frame {frame}, got stamp {tag}");
            ensure!([depth, confidence, weight].iter().all(|v| (0.0..=1.0).contains(v))
                && before.iter().chain(&after).all(|v| v.is_finite()), "invalid light field at {x},{y}");
            if weight > 0. {
                ensure!(depth > 0. && confidence > 0., "invalid light field acceptance at {x},{y}");
                accepted += 1;
                confidence_sum += confidence as f64;
                weight_sum += weight as f64;
                changed += u32::from(before != after);
                for c in 0..4 {
                    delta[c] += (before[c] - after[c]).abs() as f64;
                }
            } else {
                ensure!(before == after, "light field fallback changed at {x},{y}");
                sky += u32::from(depth == 0.);
                zero_confidence += u32::from(depth > 0. && confidence == 0.);
            }
        }
    }
    let mut samples = Vec::new();
    for &point in uv {
        ensure!(point.iter().all(|v| (0.0..=1.0).contains(v)), "invalid light field UV");
        let [x, y] = [0, 1].map(|i| ((point[i] * size[i] as f32).round() as u32).min(size[i] - 1));
        let ([depth, confidence, weight, _], before, after) = read(x, y);
        samples.push(json!({
            "uv":point, "ao_pixel":[x,y], "depth_pixel":[2*x,2*y], "reverse_z":depth,
            "confidence":confidence, "weight":weight, "accepted":weight > 0.,
            "before_rgba":before, "after_rgba":after,
        }));
    }
    Ok(json!({
        "scope":"After AO, before contact. Forward surfaces read this target on their next frame.",
        "cache_frame":frame, "size":size, "sky":sky, "accepted":accepted,
        "fallback":size[0] * size[1] - sky - accepted, "zero_confidence":zero_confidence, "changed":changed,
        "accepted_confidence_sum":confidence_sum, "accepted_weight_sum":weight_sum,
        "accepted_absolute_delta_sum_rgba":delta, "samples":samples,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_field_evidence_separates_fallback_sky_and_unchanged_acceptance() {
        // Only the first row is active. Ignore uninitialized padding in
        // the larger allocation. The last texel accepts without changing AO.
        let pitch = 256;
        let plane = 2 * pitch;
        let mut data = vec![0u8; 4 * plane];
        for (x, values) in [
            [0f32, 0., 0., 8.],
            [0.1, 0., 0., 8.],
            [0.2, 1., 0.5, 8.],
            [0.3, 0.5, 0.25, 8.],
        ].iter().enumerate() {
            let start = 2 * plane + x * 16;
            data[start..start+16].copy_from_slice(bytemuck::bytes_of(values));
        }
        let alpha = plane + 2 * 8 + 6;
        data[alpha..alpha+2].copy_from_slice(&0x3800u16.to_le_bytes());
        let report = summarize(&data, pitch, [4,1], 7, &[[0.5, 0.], [1., 1.]]).unwrap();
        assert_eq!(report["sky"], 1);
        assert_eq!(report["fallback"], 1);
        assert_eq!(report["zero_confidence"], 1);
        assert_eq!(report["accepted"], 2);
        assert_eq!(report["changed"], 1);
        assert_eq!(report["samples"][0]["after_rgba"][3], 0.5);
        assert_eq!(report["samples"][1]["depth_pixel"], json!([6,0]));
        assert!(summarize(&data, pitch, [4,1], 8, &[]).is_err());
        assert!(summarize(&data, pitch, [4,2], 7, &[]).is_err());
        data.fill(0);
        assert!(summarize(&data, pitch, [4,1], 0, &[]).is_err());
    }
}
