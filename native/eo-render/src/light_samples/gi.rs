//! Read the final half-rate GI supplied to the composite. Donor keys describe
//! this frame's gather, independently of temporal reuse and full-rate ownership.
use super::*;

pub(super) const NAMES: [&str; 3] = ["gi_irradiance", "gi_depth", "gi_moments"];

pub(super) struct Capture {
    frame: u32,
    full: [u32; 2],
    start: Option<usize>,
    contact: Option<Value>,
    choices: bool,
}

impl Samples {
    /// Called only on the selected draw, after both the GI and the composite.
    /// A GI history reset can change the half-rate frame independently of the
    /// cumulative trace clock. Save both, never equate them to the clip tick.
    pub(super) fn stamp_clip_gi(&self, renderer: &crate::Renderer) {
        if !crate::rt_scene::lumen_evidence::enabled() {
            return;
        }
        let Some(gi) = renderer.rt_gi() else { return };
        let stats = gi.stats();
        let field = renderer.look.compiled_features().light_field;
        let room = renderer.rt_contact.as_ref().and_then(|pass| pass.room_shade()).is_some();
        let mut f = self.frame.lock().unwrap();
        let serial = f.serial;
        if let Some(gather) = &mut f.gi {
            gather.stamp(serial, stats, field, room);
        }
    }

    pub(crate) fn capture_gi(
        &self,
        enc: &mut wgpu::CommandEncoder,
        frame: u32,
        size: (u32, u32),
        views: [&wgpu::TextureView; 3],
        choice: Option<&wgpu::TextureView>,
    ) {
        let full = [size.0, size.1];
        let half = full.map(|d| (d / 2).max(1));
        let mut f = self.frame.lock().unwrap();
        // The existing raster samples address the entire allocation. Never
        // claim correspondence with inactive texels outside a DRS subrect.
        let aligned = f.layers.first().is_some_and(|l| l.name == "raster" && l.size == full)
            && views.iter().all(|v| [v.texture().width(), v.texture().height()] == half);
        let start = aligned.then_some(f.layers.len());
        let choice = choice.map(|v| v.texture()).filter(|t| {
            t.format() == F::R32Float && [t.width(), t.height()] == half
                && t.sample_count() == 1 && t.usage().contains(wgpu::TextureUsages::COPY_SRC)
        });
        f.gi = Some(Capture { frame, full, start, contact: None, choices: choice.is_some() });
        drop(f);
        if aligned {
            for (name, view) in NAMES.into_iter().zip(views) {
                self.capture(enc, name, view);
            }
            if let (Some(layer), Some(texture)) = (start, choice) {
                let info = Layer {
                    name: NAMES[0], size: half, format: F::Rgba16Float, side: patch_side(full, half),
                };
                // Half-rate patches use at most 16 RGBA16F pixels per
                // row. The remaining 128 bytes are untouched padding.
                assert!(info.side <= 16 && 16 * 8 + 16 * 4 <= PITCH);
                for (i, &uv) in self.uv.iter().enumerate() {
                    let ([x, y], _) = info.location(uv, full);
                    enc.copy_texture_to_buffer(
                        wgpu::TexelCopyTextureInfo {
                            texture, mip_level: 0, origin: wgpu::Origin3d { x, y, z: 0 },
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::TexelCopyBufferInfo {
                            buffer: &self.buffer,
                            layout: wgpu::TexelCopyBufferLayout {
                                offset: choice_start(layer, self.uv.len(), i),
                                bytes_per_row: Some(PITCH), rows_per_image: None,
                            },
                        },
                        wgpu::Extent3d { width: info.side, height: info.side, depth_or_array_layers: 1 },
                    );
                }
            }
        }
    }
}

fn choice_start(layer: usize, n: usize, i: usize) -> u64 {
    layer_offset(layer, n, i) + 16 * 8
}

fn choice_at(bytes: &[u8], offset: usize) -> Result<Option<bool>> {
    let code = bytes.get(offset..offset + 4).ok_or_else(|| anyhow::anyhow!("missing GI choice"))?;
    match f32::from_le_bytes(code.try_into().unwrap()) {
        0. => Ok(None),
        1. => Ok(Some(false)),
        2. => Ok(Some(true)),
        n => anyhow::bail!("unrecognized GI choice {n}"),
    }
}

#[derive(Clone, Copy)]
struct Surface {
    half_pixel: [u32; 2],
    depth: f32,
    rgb: [f32; 3],
    lite_field: Option<bool>,
}

impl Surface {
    fn json(self) -> Value {
        json!({"half_pixel":self.half_pixel, "depth":self.depth, "rgb":self.rgb, "lite_field":self.lite_field})
    }
}

const ROUTES: [&str; 4] = ["invalid_depth", "unclassified", "per_receiver", "screen_probes"];

fn route(format: F, z: [f32; 4], full: [u32; 2]) -> Result<usize> {
    if z[0] <= 0. {
        return Ok(0);
    }
    // R32F and RG32F have no ownership data. Never infer a fallback
    // from a synthesized channel or an unrepresentable support grid.
    if format != F::Rgba32Float || full.iter().any(|&v| v > 16384) {
        return Ok(1);
    }
    let limit = full[0].div_ceil(16) * full[1].div_ceil(16) * 16;
    ensure!(
        z[2].fract() == 0. && z[2] >= 0. && z[2] < limit as f32
            && (z[2] == 0. || (z[2] as u32 & 15) != 0)
            && z[3].fract() == 0. && (0.0..=511.0).contains(&z[3]),
        "invalid GI donor key or ownership mask {z:?}"
    );
    Ok(if z[2] == 0. { 2 } else { 3 })
}

// The last half-rate cell may span three full pixels per axis.
fn owns(mask: u32, p: [u32; 2], hp: [u32; 2]) -> bool {
    let bit = (p[0] - 2 * hp[0]) + 3 * (p[1] - 2 * hp[1]);
    mask & 1 != 0 && mask & (1 << bit) != 0
}

impl Capture {
    fn stamp(&mut self, serial: u64, stats: crate::rt_gi::RtGiStats, field: bool, room: bool) {
        self.contact = Some(json!({
            "scene_frame":serial, "gi_trace":stats.traced_frames, "gi_frame":stats.frames,
            "submitted_frames":stats.gi_contact_frames, "active":stats.gi_contact_last,
            "light_field":field, "room_shade_made":room
        }));
    }

    pub(super) fn read(&self, layers: &[Layer], uv: &[[f32; 2]], bytes: &[u8]) -> Result<Value> {
        let Some(start) = self.start else {
            return Ok(json!({"status":"unaligned_extent","frame":self.frame,"active":self.full}));
        };
        let planes = layers.get(start..start + 3).ok_or_else(|| anyhow::anyhow!("missing GI planes"))?;
        let side = planes[0].side;
        ensure!(
            planes.iter().zip(NAMES).all(|(l, name)| l.name == name && l.side == side)
                && planes[0].format == F::Rgba16Float
                && matches!(planes[1].format, F::R32Float | F::Rg32Float | F::Rgba32Float)
                && planes[2].format == F::Rgba32Float,
            "incompatible GI sample planes"
        );
        let mut patches = Vec::with_capacity(uv.len());
        for (i, &coord) in uv.iter().enumerate() {
            let p = pixel(coord, self.full);
            let (origin, hp) = planes[0].location(coord, self.full);
            let mut counts = [[0u32; 4]; 4];
            let mut center = Value::Null;
            let mut edge = None;
            let mut jump = 0.;
            let mut above: Vec<Option<Surface>> = vec![None; side as usize];
            for y in 0..side {
                let mut left = None;
                for x in 0..side {
                    let [gi, z, moments] = [0, 1, 2].map(|k| {
                        let l = &planes[k];
                        let base = STATE + BYTES * ((start + k) * uv.len() + i) as u64;
                        let at = base as usize + (y * PITCH) as usize
                            + x as usize * bytes_per_pixel(l.format).unwrap();
                        l.linear_sample(&bytes[at..])
                    });
                    let r = route(planes[1].format, z, self.full)?;
                    let fresh = r != 0 && moments[0] == 1.;
                    let black = r != 0 && gi[..3] == [0.; 3];
                    counts[r][0] += 1;
                    counts[r][1] += u32::from(fresh);
                    counts[r][2] += u32::from(black);
                    counts[r][3] += u32::from(fresh && black);
                    let q = [origin[0] + x, origin[1] + y];
                    let lite_field = if self.choices && r != 0 && z[0].is_finite() {
                        let at = choice_start(start, uv.len(), i) as usize + (y * PITCH + 4 * x) as usize;
                        choice_at(bytes, at)?
                    } else {
                        None
                    };
                    let here = (r != 0 && z[0].is_finite() && gi[..3].iter().all(|v| v.is_finite()))
                        .then(|| Surface { half_pixel:q, depth:z[0], rgb:[gi[0],gi[1],gi[2]], lite_field });
                    if let Some(a) = here {
                        for b in [left, above[x as usize]].into_iter().flatten() {
                            let diff = (a.depth - b.depth).abs();
                            if diff > jump {
                                jump = diff;
                                edge = Some(if a.depth < b.depth { (a,b) } else { (b,a) });
                            }
                        }
                    }
                    left = here;
                    above[x as usize] = here;
                    if q == hp {
                        let donor = (r >= 2).then_some(z[2] as u32);
                        let mask = (r >= 2).then_some(z[3] as u32);
                        center = json!({
                            "raster_pixel":p, "half_pixel":hp, "trace_pixel":hp.map(|v| 2*v),
                            "lite_field":lite_field, "gather":ROUTES[r], "donor_key":donor, "ownership_mask":mask,
                            "owns_pixel":mask.map(|m| owns(m,p,hp)),
                            "effective_history_frames":(r != 0).then_some(moments[0]),
                            "filtered_open_share":(r != 0).then_some(gi[3]),
                            "filtered_rgb":(r != 0).then_some(&gi[..3]),
                            "zero_rgb_f16":(r != 0).then_some(black)
                        });
                    }
                }
            }
            ensure!(!center.is_null(), "GI pixel outside its own readback");
            center["edge"] = edge.map_or(Value::Null, |(near,far)| {
                json!({"near":near.json(), "far":far.json()})
            });
            for (name, [n, fresh, zero, both]) in ROUTES.into_iter().zip(counts) {
                center["counts"][name] = json!({
                    "receivers":n, "one_frame":fresh, "zero_rgb_f16":zero, "one_frame_zero":both
                });
            }
            patches.push(center);
        }
        let mut result = json!({
            "status":"recorded", "frame":self.frame, "active":self.full,
            "scope":"Half-rate filtered GI before upsampling. Ownership permits a tap, subject to full-rate depth, material and fade. Counts cover the sampled half-rate patch. Effective history is capped. Black includes stored RGB zero only. The composite may add environment light through the open share.",
            "choice_scope":"This trace only. True selects the Lite field. False selects the receiver ray path. Null means invalid or unobserved. The edge is the largest positive view-depth jump between adjacent valid horizontal or vertical half-rate samples.",
            "patches":patches
        });
        if let Some(contact) = &self.contact {
            result["contact"] = contact.clone();
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_samples_gi_follows_odd_pixels_and_last_footprint() {
        let half = Layer { name: NAMES[0], format: F::Rgba16Float, size: [960, 540], side: 16 };
        let uv = [1115.2 / 1920., 347.2 / 1080.];
        let (origin, hp) = half.location(uv, [1920, 1080]);
        assert_eq!((origin, hp), ([549, 165], [557, 173]));
        assert_eq!(pixel(uv, half.size), [558, 174]);
        assert!(owns(17, [1115, 347], hp));
        assert!(!owns(1, [1115, 347], hp));
        let (_, edge) = half.location([1., 1.], [1921, 1081]);
        assert_eq!(edge, [959, 539]);
        assert!(owns(257, [1920, 1080], edge));
        assert!(!owns(256, [1920, 1080], edge));
    }

    #[test]
    fn light_samples_gi_does_not_infer_keys_from_missing_channels() {
        let full = [1920, 1080];
        for format in [F::R32Float, F::Rg32Float] {
            assert_eq!(route(format, [15., 1., 0., 1.], full).unwrap(), 1);
        }
        assert_eq!(route(F::Rgba32Float, [-1.; 4], full).unwrap(), 0);
        assert!(route(F::Rgba32Float, [15., 1., 16., 1.], full).is_err());
        assert!(route(F::Rgba32Float, [15., 1., 1., 2.5], full).is_err());
    }

    #[test]
    fn light_samples_gi_routes_field_at_the_original_half_pixel_and_adjacent_edge() {
        let full = [33, 33];
        let n = patch_side(full, [16, 16]);
        let sample = Capture { frame: 3, full, start: Some(1), contact: None, choices: true };
        let layer = |name, format| Layer { name, format, size:[16,16], side:n };
        let layers = [
            layer("raster", F::Rgba16Float), layer(NAMES[0], F::Rgba16Float),
            layer(NAMES[1], F::Rg32Float), layer(NAMES[2], F::Rgba32Float),
        ];
        let uv = [[0., 0.], [1., 1.]];
        let mut bytes = vec![0; (STATE + 8*BYTES) as usize];
        let at = |layer: usize, x: usize, y: usize| layer_offset(layer, 2, 1) as usize + y * PITCH as usize + x * 8usize;
        let tag = |x: usize, y: usize| choice_start(1, 2, 1) as usize + y * PITCH as usize + x * 4usize;
        let last = n as usize - 1;
        // A distant valid texel across an invalid gap cannot win the edge.
        for (x, y, z, code) in [
            (last, last, 2f32, 2f32), (last - 1, last, 8., 1.),
            (last, last - 1, 4., 1.), (last - 3, last, 30., 0.)
        ] {
            let pos = at(2, x, y);
            bytes[pos..pos+4].copy_from_slice(&z.to_le_bytes());
            let pos = tag(x,y);
            bytes[pos..pos+4].copy_from_slice(&code.to_le_bytes());
        }
        let red = at(1, last-1, last);
        bytes[red..red+2].copy_from_slice(&0x3c00u16.to_le_bytes());
        let record = sample.read(&layers, &uv, &bytes).unwrap();
        assert!(record["patches"][0]["lite_field"].is_null());
        let patch = &record["patches"][1];
        assert_eq!(patch["half_pixel"], json!([15,15]));
        assert_eq!(patch["lite_field"], true);
        assert_eq!(patch["gather"], "unclassified");
        assert_eq!(patch["zero_rgb_f16"], true);
        assert_eq!(patch["edge"]["near"]["depth"], 2.);
        assert_eq!(patch["edge"]["near"]["lite_field"], true);
        assert_eq!(patch["edge"]["far"]["lite_field"], false);
        assert_eq!(patch["edge"]["far"]["rgb"], json!([1.,0.,0.]));
        let pos = tag(last,last);
        bytes[pos..pos+4].copy_from_slice(&3f32.to_le_bytes());
        assert!(sample.read(&layers, &uv, &bytes).is_err());
        assert!(choice_at(&[], 0).is_err());
        assert_eq!(choice_at(&[0; 4], 0).unwrap(), None);
    }

    #[test]
    fn light_samples_gi_distinguishes_black_history_and_smallest_half() {
        let mut read = Capture { frame: 95, full: [4, 4], start: Some(1), contact: None, choices: false };
        let layer = |name, format| Layer { name, format, size:[2, 2], side:2 };
        let layers = [
            layer("raster", F::Rgba16Float),
            layer(NAMES[0], F::Rgba16Float),
            layer(NAMES[1], F::Rgba32Float),
            layer(NAMES[2], F::Rgba32Float),
        ];
        let uv = [[0., 0.], [0.75, 0.75]];
        let mut bytes = vec![0u8; (STATE + 8*BYTES) as usize];
        let base = |layer: u64| (STATE + (2*layer+1)*BYTES) as usize + PITCH as usize;
        // The next texel's smallest nonzero fp16 value is not black.
        bytes[base(1)] = 1;
        // The black centre can still admit sky through its half-float alpha.
        bytes[base(1) + 14..base(1) + 16].copy_from_slice(&0x3800u16.to_le_bytes());
        for (layer, values) in [
            (2, [5f32, 1., 3., 27., 5., 1., 0., 1.]),
            (3, [7f32, 0., 0., 0., 1., 0., 0., 0.]),
        ] {
            for (i, v) in values.into_iter().enumerate() {
                let at = base(layer) + i*4;
                bytes[at..at+4].copy_from_slice(&v.to_le_bytes());
            }
        }
        assert!(read.read(&layers, &uv, &bytes).unwrap().get("contact").is_none());
        let stats = crate::rt_gi::RtGiStats {
            frames: 131, traced_frames: 126, gi_contact_frames: 115, gi_contact_last: true,
            ..Default::default()
        };
        read.stamp(160, stats, true, false);
        let record = read.read(&layers, &uv, &bytes).unwrap();
        assert_eq!(record["frame"], 95);
        assert_eq!(record["contact"], json!({
            "scene_frame":160, "gi_trace":126, "gi_frame":131, "submitted_frames":115,
            "active":true, "light_field":true, "room_shade_made":false
        }));
        read.start = None;
        assert!(read.read(&layers, &uv, &bytes).unwrap().get("contact").is_none());
        assert_eq!(record["patches"][0]["gather"], "invalid_depth");
        let patch = &record["patches"][1];
        assert_eq!(patch["gather"], "per_receiver");
        assert!(patch["lite_field"].is_null());
        assert!(patch["edge"].is_null());
        assert_eq!(patch["owns_pixel"], false);
        assert_eq!(patch["filtered_open_share"], 0.5);
        assert_eq!(patch["effective_history_frames"], 1.);
        assert_eq!(patch["zero_rgb_f16"], true);
        assert_eq!(patch["counts"]["per_receiver"]["one_frame_zero"], 1);
        assert_eq!(patch["counts"]["screen_probes"]["zero_rgb_f16"], 0);
        assert_eq!(patch["counts"]["invalid_depth"]["receivers"], 2);
    }
}
