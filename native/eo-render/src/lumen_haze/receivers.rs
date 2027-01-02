//! Fixed-shot observation of one real sky resolve, after water and glass.
//! No added lighting, material replay, overlay or geometry prepass.
use crate::rt_waves::swap;
use anyhow::{Result, ensure};
use serde_json::{Value, json};

const BINDING: u32 = 26;
const PIXELS: usize = 64 * 36;
const WORDS: usize = 24;
const BYTES: u64 = ((4 + PIXELS * WORDS) * 4) as u64;

fn requested() -> bool {
    let line = crate::rt_gi::process_args();
    // Play can prepend --lumen-haze to unrelated shot requests. Only
    // instrument an explicit choice in the fixed-light request itself.
    let start = line
        .iter()
        .position(|s| s == "--measured-defaults")
        .map_or(0, |i| i + 1);
    let args = &line[start..];
    crate::rt_scene::lumen_evidence::enabled()
        && args.iter().any(|s| s == "--shots")
        && args.iter().any(|s| super::accepts(s))
        && ["--light-samples", "--scene-light-capture"]
            .into_iter()
            .all(|key| args.iter().any(|s| s == key))
}

pub(crate) fn enabled(device: &wgpu::Device) -> bool {
    // The water group has four storage buffers including this one. The
    // shared look has up to eight. The sky resolve alone has only two.
    requested() && device.limits().max_storage_buffers_per_shader_stage >= 12
}

pub(crate) fn entry() -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: BINDING,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(BYTES),
        },
        count: None,
    }
}

pub(crate) fn allocate(
    device: &wgpu::Device,
    layout: &mut Vec<wgpu::BindGroupLayoutEntry>,
) -> Option<wgpu::Buffer> {
    enabled(device).then(|| {
        layout.push(entry());
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shot haze receivers"),
            size: BYTES,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    })
}

pub(crate) fn bind<'a>(slot: &'a Option<wgpu::Buffer>, group: &mut Vec<wgpu::BindGroupEntry<'a>>) {
    if let Some(buffer) = slot {
        group.push(wgpu::BindGroupEntry {
            binding: BINDING,
            resource: buffer.as_entire_binding(),
        });
    }
}

fn parts() -> (&'static str, &'static str, &'static str, &'static str) {
    let (common, body) = crate::wgsl!("receivers.wgsl")
        .split_once("// hz:water")
        .unwrap();
    let (sea, body) = body.split_once("// hz:resolve").unwrap();
    let (resolve, glass) = body.split_once("// hz:glass").unwrap();
    (common, sea, resolve, glass)
}

pub(crate) fn water(mut source: String, active: bool) -> String {
    if active {
        let (common, sea, ..) = parts();
        let copy = source.find("fn fs_copy(").unwrap();
        let end = source[copy..]
            .find("    return vec4<f32>(out, 1.0);")
            .unwrap();
        source.insert_str(copy + end, "    hz_sea(i.clip, out);\n");
        source.push_str(common);
        source.push_str(sea);
    }
    source
}

pub(crate) fn resolve(mut source: String, active: bool) -> String {
    if !active {
        return source;
    }
    let (common, _, observe, pane) = parts();
    let haze = super::launched();
    let fallback = "fn hz_pane(p: vec2i, size: vec2i) -> vec2f { return vec2f(0.); }";
    let glass = if source.contains("fn lr_pane_word(") {
        pane
    } else {
        fallback
    };
    let start = source.find("fn rs_lit_fog(").unwrap();
    let fresh = source[start..].find("    var s = 1.0;").unwrap();
    source.insert_str(start + fresh, "    hz_samples += 1u;\n");
    let (before, keep) = if haze {
        ("lhz_bare", "lhz_keep")
    } else {
        swap(
            &mut source,
            "    c = c + lit;",
            "    let hz_before = c;\n    c = c + lit;",
        );
        ("hz_before", "1.")
    };
    // Observe the actual result before temporal filtering and the NaN guard.
    let body = source.find("fn rs_resolve_impl(").unwrap();
    let check = source[body..].find("    if (any(c != c)) {").unwrap();
    source.insert_str(
        body + check,
        &format!("    hz_compose(p, dims, out_dims, dist, sea_t, {before}, {keep}, lit, c);\n"),
    );
    source.push_str(common);
    source.push_str(observe);
    source.push_str(glass);
    source
}

impl crate::Renderer {
    /// The same fixed-shot candidate owns the water draw and its resolve.
    pub fn arm_haze_receivers(&self, frame: usize) {
        if let Some(buffer) = &self.look.sky.haze_receivers {
            let mut clear = vec![0u32; BYTES as usize / 4];
            clear[0] = frame as u32;
            self.queue
                .write_buffer(buffer, 0, bytemuck::cast_slice(&clear));
        }
    }

    /// This also runs without hardware GI. The fallback is observed directly.
    pub fn read_haze_receivers(
        &self,
        ctx: &crate::GpuContext,
        frame: usize,
    ) -> Result<Option<Value>> {
        let Some(buffer) = &self.look.sky.haze_receivers else {
            return Ok(requested()
                .then(|| json!({"state":"unavailable", "reason":"fragment storage limits"})));
        };
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("saved haze receivers"),
            size: BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buffer, 0, &staging, 0, BYTES);
        enc.clear_buffer(buffer, 0, Some(16));
        ctx.queue.submit([enc.finish()]);
        let bytes = crate::read_mapped(ctx, &staging)?;
        let mut result = report(&bytes, frame, self.look.sky.frame_index())?;
        result["haze"] = super::status(&self.lit_fog);
        Ok(Some(result))
    }
}

fn report(bytes: &[u8], frame: usize, sky: u32) -> Result<Value> {
    use crate::ambient_bake::f16_value;
    ensure!(
        bytes.len() == BYTES as usize
            && frame != 0
            && u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as usize == frame,
        "Stale haze candidate"
    );
    let mut samples = Vec::new();
    let mut size = None;
    let xy = |word: u32| [word & 65535, word >> 16];
    for (index, chunk) in bytes[16..].chunks_exact(WORDS * 4).enumerate() {
        let data: [u32; WORDS] = bytemuck::pod_read_unaligned(chunk);
        if data[1] == 0 {
            continue;
        }
        let pixel = xy(data[4]);
        let extent = xy(data[6]);
        ensure!(
            data[1] == 1 && data[5] == sky && size.is_none_or(|s| s == extent),
            "Repeated or stale sky resolve"
        );
        size = Some(extent);
        let dx = extent[0].div_ceil(64);
        let dy = extent[1].div_ceil(36);
        ensure!(
            pixel
                == [
                    index as u32 % 64 * dx + dx / 2,
                    index as u32 / 64 * dy + dy / 2
                ]
                && pixel[0] < extent[0]
                && pixel[1] < extent[1],
            "Wrong resolve coordinate"
        );
        let f = data.map(f32::from_bits);
        ensure!(
            f[8..].iter().all(|v| v.is_finite()),
            "Nonfinite haze sample"
        );
        // An analytical sea-plane crossing alone is insufficient. Exclude
        // hidden water, competing surface fragments, and post-water overlays.
        let sea = (data[0] == 1)
            .then(|| {
                [
                    f16_value(data[2] as u16),
                    f16_value((data[2] >> 16) as u16),
                    f16_value(data[3] as u16),
                ]
            })
            .filter(|rgb| rgb.iter().all(|c| c.is_finite()));
        samples.push(json!({
            "pixel":pixel, "uses":data[7] & 0x7fff_ffff, "sea_stop":data[7] >> 31 != 0,
            "water_writers":data[0], "water_rgb":sea, "hdr_rgb":&f[8..11],
            "glass_depth":f[11], "glass_through":f[23], "distance":f[19],
            "before":&f[12..15], "keep":f[15], "scatter":&f[16..19], "after":&f[20..23],
        }));
    }
    Ok(json!({
        "state":if samples.is_empty() { "no_native_resolve" } else { "recorded" },
        "size":size, "shot_frame":frame, "sky_frame":sky, "samples":samples,
        "scope":"Single native-resolution composite before temporal filtering. Water requires the 1x copy path. Glass uses an inline front layer with backing."
    }))
}

#[cfg(test)]
mod tests;
