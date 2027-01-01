//! One temporal record per sampled reflection texel. Its three single-texel
//! copies occupy unused rows at the end of the existing half-rate depth patch.
//! No new textures, staging buffers, passes or mappings.
use super::*;

const PLANES: [F; 3] = [F::Rgba16Float, F::Rgba16Float, F::Rgba32Float];
const FIRST_ROW: u32 = SIDE - PLANES.len() as u32;

pub(super) struct Capture {
    depth: usize,
    environment: usize,
    normal: usize,
    lumen: bool,
    reprojection: bool,
}

impl Samples {
    pub(crate) fn capture_reflection(
        &self,
        enc: &mut wgpu::CommandEncoder,
        pass: &crate::rt_reflect::RtReflect,
        color: &wgpu::TextureView,
    ) {
        if let Some(planes) = pass.filter_samples(color) {
            self.copy_filter(enc, pass.lumen_reflections_active(), crate::rt_reflect::capture_reprojection(), planes.each_ref());
        }
    }

    fn copy_filter(
        &self,
        enc: &mut wgpu::CommandEncoder,
        lumen: bool,
        reprojection: bool,
        planes: [&wgpu::TextureView; 3],
    ) {
        let mut f = self.frame.lock().unwrap();
        let Some(record) = Capture::new(&f.layers, lumen, reprojection) else {
            return;
        };
        let depth = &f.layers[record.depth];
        let aligned = planes.iter().zip(PLANES).all(|(view, format)| {
            let t = view.texture();
            t.format() == format
                && [t.width(), t.height()] == depth.size
                && t.sample_count() == 1
                && t.usage().contains(wgpu::TextureUsages::COPY_SRC)
        });
        if !aligned {
            return;
        }
        for (i, &uv) in self.uv.iter().enumerate() {
            let (_, [x, y]) = depth.location(uv, f.layers[0].size);
            for (plane, view) in planes.iter().enumerate() {
                let offset = record.offset(self.uv.len(), i, plane);
                enc.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        origin: wgpu::Origin3d { x, y, z: 0 },
                        ..view.texture().as_image_copy()
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &self.buffer,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset,
                            bytes_per_row: None,
                            rows_per_image: None,
                        },
                    },
                    wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
        f.reflection = Some(record);
    }
}

impl Capture {
    fn new(layers: &[Layer], lumen: bool, reprojection: bool) -> Option<Self> {
        let full = layers.first().filter(|l| l.name == "raster")?.size;
        let half = full.map(|n| (n / 2).max(1));
        let environment = layers.iter().position(|l| {
            l.name == "environment" && l.size == full && l.format == F::Rgba16Float && l.side >= 5
        })?;
        let normal = layers.iter().position(|l| {
            l.name == "normal" && l.size == full && l.format == F::Rgb10a2Unorm && l.side >= 5
        })?;
        let [.., color, depth] = layers else {
            return None;
        };
        if color.name != "ray_radiance"
            || depth.name != "ray_depth"
            || color.size != half
            || depth.size != half
            || color.format != F::Rgba16Float
            || depth.format != F::R32Float
            || depth.side > FIRST_ROW
        {
            return None;
        }
        Some(Self {
            depth: layers.len() - 1,
            environment,
            normal,
            lumen,
            reprojection,
        })
    }

    fn offset(&self, count: usize, point: usize, plane: usize) -> u64 {
        layer_offset(self.depth, count, point) + u64::from((FIRST_ROW + plane as u32) * PITCH)
    }

    pub(super) fn read(
        &self,
        frame: u64,
        layers: &[Layer],
        uv: &[[f32; 2]],
        bytes: &[u8],
    ) -> Result<Value> {
        let full = layers[0].size;
        let mut patches = Vec::with_capacity(uv.len());
        for (i, &point) in uv.iter().enumerate() {
            // rr_temporal uses the even full-rate pixel at this exact
            // ray center. The ordinary environment patch center may be odd.
            let (_, pixel) = layers[self.depth].location(point, full);
            let receiver = pixel.map(|x| 2 * x);
            let read_receiver = |index: usize| -> Result<[f32; 4]> {
                let layer = &layers[index];
                let (origin, _) = layer.location(point, full);
                ensure!(
                    (0..2).all(|i| (origin[i]..origin[i] + layer.side).contains(&receiver[i])),
                    "reflection receiver outside {} patch", layer.name
                );
                let stride = bytes_per_pixel(layer.format).unwrap() as u32;
                let at = layer_offset(index, uv.len(), i)
                    + u64::from((receiver[1] - origin[1]) * PITCH + (receiver[0] - origin[0]) * stride);
                Ok(decode(layer.format, &bytes[at as usize..]))
            };
            let finish = read_receiver(self.environment)?[3];
            let normal = read_receiver(self.normal)?;
            let values = std::array::from_fn::<_, 3, _>(|k| {
                let at = self.offset(uv.len(), i, k);
                decode(PLANES[k], &bytes[at as usize..])
            });
            ensure!(
                finish.is_finite() && values.iter().flatten().all(|x| x.is_finite()),
                "nonfinite reflection filter sample"
            );
            let [input, temporal, history] = values;
            patches.push(json!({
                "pixel":pixel, "receiver_pixel":receiver, "roughness":finish.abs(), "lake":finish < 0.,
                "receiver_normal":normal, "disoccluded":self.reprojection.then_some(history[3] <= -2.),
                "input":input, "temporal":temporal, "frames":history[0], "moments":&history[1..3],
            }));
        }
        Ok(json!({"frame":frame,"lumen":self.lumen,"patches":patches}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::util::DeviceExt;

    #[test]
    fn light_samples_reflection_matches_the_traced_receiver_and_clears_skipped_draws_gpu() {
        let opts = crate::GpuOptions::default();
        let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).unwrap();
        let d = &ctx.device;
        let samples = Samples::new(d, vec![[0.375; 2], [1.; 2]]).unwrap();
        let image = |format, side, data: &[u8]| {
            let size = wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 1,
            };
            d.create_texture_with_data(
                &ctx.queue,
                &wgpu::TextureDescriptor {
                    label: None,
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    view_formats: &[],
                    usage: wgpu::TextureUsages::COPY_SRC,
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                data,
            )
            .create_view(&Default::default())
        };
        let mut finish = [[0u16; 4]; 81];
        finish[4 * 9 + 4][3] = 0x3400;
        finish[6 * 9 + 6][3] = 0xb800;
        let env = image(F::Rgba16Float, 9, bytemuck::cast_slice(&finish));
        let mut normals = [0u32; 81];
        normals[4 * 9 + 4] = 0x800003ff;
        let normal = image(F::Rgb10a2Unorm, 9, bytemuck::cast_slice(&normals));
        let z = image(F::R32Float, 4, bytemuck::cast_slice(&[5f32; 16]));
        let input = image(
            F::Rgba16Float,
            4,
            bytemuck::cast_slice(&[[0x4000u16; 4]; 16]),
        );
        let temporal = image(
            F::Rgba16Float,
            4,
            bytemuck::cast_slice(&[[0x3c00u16; 4]; 16]),
        );
        let mut history = [[0f32; 4]; 16];
        history[10] = [2.5, 1., 1.25, 5.25];
        let moments = image(F::Rgba32Float, 4, bytemuck::cast_slice(&history));
        history[10] = [1., 1., 1., -2.];
        let revealed = image(F::Rgba32Float, 4, bytemuck::cast_slice(&history));
        for frame in 1..=3 {
            samples.begin();
            let mut enc = d.create_command_encoder(&Default::default());
            samples.capture(&mut enc, "raster", &env);
            samples.capture(&mut enc, "normal", &normal);
            samples.capture(&mut enc, "environment", &env);
            samples.capture(&mut enc, "ray_radiance", &temporal);
            samples.capture(&mut enc, "ray_depth", &z);
            if frame != 3 {
                let plane = if frame == 1 { &moments } else { &revealed };
                samples.copy_filter(&mut enc, frame == 1, true, [&input, &temporal, plane]);
            }
            ctx.queue.submit([enc.finish()]);
            let result = samples.read(&ctx).unwrap();
            let record = &result["reflection_filter"];
            if frame == 3 {
                assert!(record.is_null());
                continue;
            }
            assert_eq!(record["frame"], frame);
            assert_eq!(record["lumen"], frame == 1);
            let p = &record["patches"][0];
            assert_eq!(p["pixel"], json!([2, 2]));
            assert_eq!(p["receiver_pixel"], json!([4, 4]));
            assert_eq!(p["roughness"], 0.25);
            assert_eq!(p["receiver_normal"][0], 1.);
            assert_eq!(p["disoccluded"], frame == 2);
            assert_eq!(p["frames"], if frame == 1 { 2.5 } else { 1. });
            assert_eq!(p["moments"], if frame == 1 { json!([1., 1.25]) } else { json!([1., 1.]) });
            assert_eq!(p["input"][0], 2.);
            assert_eq!(p["temporal"][0], 1.);
            let edge = &record["patches"][1];
            assert_eq!(edge["receiver_pixel"], json!([6, 6]));
            assert_eq!(edge["roughness"], 0.5);
            assert_eq!(edge["lake"], true);
            assert_eq!(edge["frames"], 0.);
            assert_eq!(result["layers"]["ray_depth"]["patches"][1]["rgba"][0], 5.);
        }
    }
}
