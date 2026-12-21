//! Bounded producer-side samples of the forward AO target. The next
//! camera reprojects world positions, so a registered pixel footprint
//! alone cannot establish that its next-frame receiver accepted the taps.
use super::*;
use crate::Renderer;

const SIDE_AO: u32 = 4;
const SLOT: u64 = (SIDE_AO * PITCH) as u64;
pub(super) const EXTRA_PER_POINT: u64 = 2 * 4 * SLOT;

fn offset(points: usize, serial: u64, layer: usize, point: usize) -> u64 {
    let bank = (serial & 1) as usize;
    STATE + BYTES * (MAX_LAYERS * points) as u64
        + SLOT * (((4 * bank + layer) * points + point) as u64)
}

struct Footprint {
    pixel: [u32; 2],
    origin: [u32; 2],
    size: [u32; 2],
    taps: [[u32; 2]; 4],
    frac: [f32; 2],
}

// Reproduce surfaces_ao_use at the centre of the addressed full pixel.
// Keep a one-texel border around the taps for independent jitter checks.
fn footprint(uv: [f32; 2], full: [u32; 2], phase: bool, drs: bool, visible: bool) -> Footprint {
    let pixel = pixel(uv, full);
    let dims = full.map(|v| (v / 2).max(1));
    let size = dims.map(|v| v.min(SIDE_AO));
    let q = [0, 1].map(|i| {
        let n = dims[i] as f32;
        let f = full[i] as f32;
        let mut u = (pixel[i] as f32 + 0.5) / f;
        if phase {
            u = ((u * f * 0.5 + 0.25) / n).clamp(0., 1.);
        }
        if drs {
            u = u.clamp(0.5 / n, 1. - 0.5 / n);
            if visible {
                u = u.min((n - 0.501) / n);
            }
        }
        u * n - 0.5
    });
    let taps = [0, 1, 2, 3].map(|k| [0, 1].map(|axis| {
        let p = q[axis].floor() as i32 + ((k >> axis) & 1);
        p.clamp(0, dims[axis] as i32 - 1) as u32
    }));
    let origin = [0, 1].map(|i| taps[0][i].saturating_sub(1).min(dims[i] - size[i]));
    Footprint { pixel, origin, size, taps, frac: q.map(|v| v - v.floor()) }
}

pub(super) struct Producer {
    serial: u64,
    full: [u32; 2],
    screen_gi: bool,
    phase: bool,
    drs: bool,
    visible: bool,
    vp: [[f32; 4]; 4],
    eye: [f32; 3],
    forward: [f32; 3],
    field: Option<u32>,
    contact: Option<u64>,
}

impl Producer {
    fn footprint(&self, uv: [f32; 2]) -> Footprint {
        footprint(uv, self.full, self.phase, self.drs, self.visible)
    }

    fn copy(&self, samples: &Samples, enc: &mut wgpu::CommandEncoder, layer: usize, view: &wgpu::TextureView) {
        for (i, &uv) in samples.uv.iter().enumerate() {
            let p = self.footprint(uv);
            let mut src = view.texture().as_image_copy();
            src.origin = wgpu::Origin3d { x: p.origin[0], y: p.origin[1], z: 0 };
            enc.copy_texture_to_buffer(src, wgpu::TexelCopyBufferInfo {
                buffer: &samples.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: offset(samples.uv.len(), self.serial, layer, i),
                    bytes_per_row: Some(PITCH), rows_per_image: None,
                },
            }, wgpu::Extent3d { width: p.size[0], height: p.size[1], depth_or_array_layers: 1 });
        }
    }

    fn read(&self, uv: &[[f32; 2]], bytes: &[u8]) -> Value {
        let mut patches = Vec::with_capacity(uv.len());
        for (i, &point) in uv.iter().enumerate() {
            let p = self.footprint(point);
            let mut rows = Vec::new();
            for y in 0..p.size[1] {
                for x in 0..p.size[0] {
                    let at = |layer: usize, stride: u32| {
                        offset(uv.len(), self.serial, layer, i) as usize + (y * PITCH + x * stride) as usize
                    };
                    let z = decode(F::R32Float, &bytes[at(0, 4)..])[0];
                    let alpha = [1, 2, 3].map(|layer| {
                        let a = at(layer, 8) + 6;
                        f16_value(u16::from_le_bytes([bytes[a], bytes[a + 1]]))
                    });
                    rows.push([z, alpha[0], alpha[1], alpha[2]]);
                }
            }
            let taps = p.taps.map(|xy| {
                let row = (xy[1] - p.origin[1]) * p.size[0] + xy[0] - p.origin[0];
                json!({"xy":xy,"row":row})
            });
            patches.push(json!({"pixel":p.pixel,"origin":p.origin,"size":p.size,
                "taps":taps,"frac":p.frac,"rows":rows}));
        }
        json!({"frame":self.serial, "full":self.full, "view_proj_cols":self.vp,
            "eye":self.eye,"forward":self.forward,
            "screen":if self.screen_gi {"filtered_screen_gi"} else {"gtao"},
            "lf_phase_correct":self.phase,"gi_visibility":self.visible,"drs_compiled":self.drs,
            "lf_cache_frame":self.field,"contact_traced_frame":self.contact,"patches":patches})
    }
}

pub(crate) struct Capture<'a> {
    samples: &'a Samples,
    view: wgpu::TextureView,
    producer: Producer,
    before: (u64, u64),
}

fn counters(r: &Renderer) -> (u64, u64) {
    (r.light_field.as_ref().map_or(0, |f| f.frames()),
     r.rt_contact.as_ref().map_or(0, |c| c.stats().traced_frames))
}

impl Samples {
    pub(crate) fn begin_ao(
        &self, enc: &mut wgpu::CommandEncoder, r: &Renderer, (screen_gi, extent): (bool, (u32, u32)),
    ) -> Option<Capture<'_>> {
        let (view, depth) = r.look.ao_target_views()?;
        let (vp, eye, forward, _) = r.look.current_camera()?;
        let full = [extent.0, extent.1];
        let half = full.map(|v| (v / 2).max(1));
        let frame = self.frame.lock().unwrap();
        if !frame.layers.first().is_some_and(|l| l.name == "raster" && l.size == full)
            || [(&view, F::Rgba16Float), (&depth, F::R32Float)].iter().any(|(v, fmt)| {
                let t = v.texture();
                t.format() != *fmt || t.sample_count() != 1 || [t.width(), t.height()] != half
                    || !t.usage().contains(wgpu::TextureUsages::COPY_SRC)
            })
        {
            return None;
        }
        let features = r.look.compiled_features();
        let producer = Producer {
            serial: frame.serial, full, screen_gi, phase: features.lf_phase_correct_active(),
            visible: features.gi_visibility, drs: features.drs, vp: vp.to_cols_array_2d(),
            eye: eye.to_array(), forward: forward.to_array(), field: None, contact: None,
        };
        drop(frame);
        producer.copy(self, enc, 0, &depth);
        producer.copy(self, enc, 1, &view);
        Some(Capture { samples: self, view, producer, before: counters(r) })
    }
}

impl Capture<'_> {
    pub(crate) fn after_field(&self, enc: &mut wgpu::CommandEncoder) {
        self.producer.copy(self.samples, enc, 2, &self.view);
    }

    pub(crate) fn finish(mut self, enc: &mut wgpu::CommandEncoder, r: &Renderer) {
        self.producer.copy(self.samples, enc, 3, &self.view);
        let after = counters(r);
        if after.0 > self.before.0 {
            self.producer.field = Some(r.rc_frame.load(std::sync::atomic::Ordering::Relaxed).wrapping_sub(1));
        }
        if after.1 > self.before.1 {
            self.producer.contact = Some(after.1);
        }
        let mut frame = self.samples.frame.lock().unwrap();
        if frame.serial == self.producer.serial {
            let slot = (frame.serial & 1) as usize;
            frame.ao[slot] = Some(self.producer);
        }
    }
}

pub(super) fn report(frame: &Frame, uv: &[[f32; 2]], bytes: &[u8]) -> Value {
    let at = |serial: u64| frame.ao[(serial & 1) as usize].as_ref()
        .filter(|p| p.serial == serial).map(|p| p.read(uv, bytes));
    json!({"scope":"Producer pixel centres. Next-frame reprojection and acceptance are separate.",
        "columns":["view_depth_m","screen_a","after_lf_a","after_contact_a"],
        "tap_order":["lo_lo","hi_lo","lo_hi","hi_hi"],
        "current":at(frame.serial),"previous":frame.serial.checked_sub(1).and_then(at)})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_samples_ao_footprint_keeps_phase_edges_and_slots_disjoint() {
        let p = footprint([0.375; 2], [8; 2], true, false, true);
        assert_eq!(p.taps, [[1, 1], [2, 1], [1, 2], [2, 2]]);
        assert_eq!(p.frac, [0.5; 2]);
        assert_eq!(footprint([0.375; 2], [8; 2], false, false, false).frac, [0.25; 2]);
        let edge = footprint([1.; 2], [9, 7], true, false, true);
        assert_eq!(edge.taps, [[3, 2]; 4]);
        assert_eq!(footprint([0.; 2], [1; 2], true, true, true).taps, [[0, 0]; 4]);
        for n in [1, 32] {
            let end = STATE + (BYTES * MAX_LAYERS as u64 + EXTRA_PER_POINT) * n as u64;
            assert_eq!(offset(n, 1, 3, n - 1) + SLOT, end);
            assert_eq!(offset(n, 1, 0, 0), offset(n, 0, 3, n - 1) + SLOT);
        }
    }

    #[test]
    #[ignore = "requires the serialized native GPU slot"]
    fn light_samples_ao_gpu_preserves_two_producers_and_stage_depth() {
        let opts = crate::GpuOptions::default();
        let ctx = GpuContext::new(GpuContext::create_instance(&opts), None, opts).unwrap();
        let d = &ctx.device;
        let s = Samples::new(d, vec![[0.375; 2], [1.; 2]]).unwrap();
        let size = wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
        let image = |format, stride, data: &[u8]| {
            let t = d.create_texture(&wgpu::TextureDescriptor {
                label: None, size, mip_level_count: 1, sample_count: 1,
                dimension: wgpu::TextureDimension::D2, format, view_formats: &[],
                usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
            });
            ctx.queue.write_texture(t.as_image_copy(), data, wgpu::TexelCopyBufferLayout {
                offset: 0, bytes_per_row: Some(stride), rows_per_image: None,
            }, size);
            t.create_view(&Default::default())
        };
        for serial in 1..=3 {
            s.begin();
            let p = Producer {
                serial, full: [8, 8], screen_gi: false, phase: true, drs: false, visible: true,
                vp: glam::Mat4::IDENTITY.to_cols_array_2d(), eye: [0.; 3], forward: [0.; 3],
                field: None, contact: None,
            };
            let mut enc = d.create_command_encoder(&Default::default());
            let z = std::array::from_fn::<_, 16, _>(|i| (100 * serial + i as u64) as f32);
            p.copy(&s, &mut enc, 0, &image(F::R32Float, 16, bytemuck::cast_slice(&z)));
            for (i, bits) in [0x3c00u16, 0x3800, 0x3400].into_iter().enumerate() {
                let rgba = [[0, 0, 0, bits]; 16];
                p.copy(&s, &mut enc, i + 1, &image(F::Rgba16Float, 32, bytemuck::cast_slice(&rgba)));
            }
            ctx.queue.submit([enc.finish()]);
            s.frame.lock().unwrap().ao[(serial & 1) as usize] = Some(p);
        }
        let output = s.read(&ctx).unwrap();
        for (key, frame) in [("previous", 2), ("current", 3)] {
            let a = &output["ao_producers"][key];
            assert_eq!(a["frame"], frame);
            let patch = &a["patches"][0];
            for (i, row) in [5, 6, 9, 10].into_iter().enumerate() {
                assert_eq!(patch["taps"][i]["row"], row);
                assert_eq!(patch["rows"][row], json!([(frame * 100 + row) as f32, 1., 0.5, 0.25]));
            }
        }
        s.begin();
        assert!(s.read(&ctx).unwrap()["ao_producers"]["current"].is_null());
    }
}
