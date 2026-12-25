//! Paired HDR and depth comparison of one production draw and one
//! private draw. No simulation, writer or sorting pass is repeated.
use super::{Record, Value, json};
use sha2::{Digest, Sha256};
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};

const W: u32 = 1920;
const H: u32 = 1080;
const HDR: usize = W as usize * H as usize * 8;
const DEPTH: usize = HDR / 2;
const SORTED: usize = 4 * HDR + 2 * DEPTH;
// 16 control points per curve, four ordered section instances.
const MAX_KEYS: usize = crate::people_strands::STRAND_SIM_VERT_CAP as usize / 16 * 4;
const CAPACITY: usize = SORTED + 4 * MAX_KEYS + 48;
const _: () = assert!(CAPACITY < 128 * 1024 * 1024);

pub(super) struct Comparison {
    pub(super) private: Record,
    pub(super) private_first: bool,
    readback: wgpu::Buffer,
    status: Arc<AtomicU8>,
}

fn image(t: &wgpu::Texture) -> wgpu::TexelCopyTextureInfo<'_> {
    wgpu::TexelCopyTextureInfo {
        texture: t,
        mip_level: 0,
        origin: wgpu::Origin3d::ZERO,
        aspect: if t.format() == wgpu::TextureFormat::Depth32Float {
            wgpu::TextureAspect::DepthOnly
        } else {
            wgpu::TextureAspect::All
        },
    }
}

impl Comparison {
    pub(super) fn prepare(
        device: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        color: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        private: Record,
        private_first: bool,
    ) -> Option<(Self, wgpu::TextureView)> {
        let c = color.texture();
        let z = depth.texture();
        let size = wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        };
        if c.format() != wgpu::TextureFormat::Rgba16Float
            || z.format() != wgpu::TextureFormat::Depth32Float
            || device.limits().max_buffer_size < CAPACITY as u64
            || [c, z].iter().any(|t| {
                t.size() != size
                    || t.sample_count() != 1
                    || !t.usage().contains(wgpu::TextureUsages::COPY_SRC)
            })
        {
            return None;
        }
        let dst = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("private resolved scalp HDR"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: c.format(),
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let pair = Self {
            private,
            private_first,
            readback: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("paired scalp readback"),
                size: CAPACITY as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            status: Arc::new(AtomicU8::new(0)),
        };
        enc.copy_texture_to_texture(image(c), image(&dst), size);
        pair.copy(enc, c, 0);
        pair.copy(enc, &dst, HDR);
        pair.copy(enc, z, 4 * HDR);
        Some((pair, dst.create_view(&Default::default())))
    }

    fn copy(&self, enc: &mut wgpu::CommandEncoder, source: &wgpu::Texture, offset: usize) {
        let row = if source.format() == wgpu::TextureFormat::Depth32Float {
            4 * W
        } else {
            8 * W
        };
        enc.copy_texture_to_buffer(
            image(source),
            wgpu::TexelCopyBufferInfo {
                buffer: &self.readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: offset as u64,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(H),
                },
            },
            source.size(),
        );
    }

    pub(super) fn finish(
        &self,
        enc: &mut wgpu::CommandEncoder,
        color: &wgpu::TextureView,
        extra: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        normal: &Record,
    ) {
        self.copy(enc, color.texture(), 2 * HDR);
        self.copy(enc, extra.texture(), 3 * HDR);
        self.copy(enc, depth.texture(), 4 * HDR + DEPTH);
        let (Some(stream), [draw]) = (&normal.stream, normal.draws.as_slice()) else {
            return;
        };
        let n = draw.instances as usize;
        if n == 0
            || n > MAX_KEYS
            || stream.size() < 4 * n as u64
            || self.private.stream.as_ref() != Some(stream)
            || !stream.usage().contains(wgpu::BufferUsages::COPY_SRC)
        {
            return;
        }
        enc.copy_buffer_to_buffer(stream, 0, &self.readback, SORTED as u64, 4 * n as u64);
        if let Some(indices) = &self.private.indices {
            enc.copy_buffer_to_buffer(indices, 0, &self.readback, (SORTED + 4 * n) as u64, 48);
        }
        let status = self.status.clone();
        enc.map_buffer_on_submit(&self.readback, wgpu::MapMode::Read, .., move |r| {
            status.store(if r.is_ok() { 1 } else { 2 }, Ordering::Release);
        });
    }

    pub(super) fn proof(&self, real: &Record) -> Value {
        let state = self.status.load(Ordering::Acquire);
        if state != 1 {
            return json!({"status":"unavailable", "map":state});
        }
        let Ok(bytes) = self.readback.slice(..).get_mapped_range() else {
            return json!({"status":"map_failed"});
        };
        let [draw] = real.draws.as_slice() else {
            return json!({"status":"ambiguous"});
        };
        let n = draw.instances as usize;
        let stream = &bytes[SORTED..SORTED + 4 * n];
        let exact_ids = permutation(stream, draw.job, draw.curves);
        let idx = self
            .private
            .indices
            .as_ref()
            .map(|_| &bytes[SORTED + 4 * n..SORTED + 4 * n + 48]);
        let index_ok =
            idx.is_none_or(|x| x == bytemuck::cast_slice::<u16, u8>(&super::study::INDICES));
        let a = &bytes[..HDR];
        let b = &bytes[HDR..2 * HDR];
        let c = &bytes[2 * HDR..3 * HDR];
        let d = &bytes[3 * HDR..4 * HDR];
        let z = &bytes[4 * HDR..4 * HDR + DEPTH];
        let u = &bytes[4 * HDR + DEPTH..SORTED];
        let hash = |data: &[u8]| -> String {
            use std::fmt::Write as _;
            let digest = Sha256::digest(data);
            let mut out = String::with_capacity(digest.len() * 2);
            for b in digest {
                let _ = write!(&mut out, "{b:02x}");
            }
            out
        };
        let mut result = compare(a, b, c, d, z, u);
        result["status"] = json!("read");
        result["sha256"] = json!({
            "before_hdr":hash(a), "private_before":hash(b),
            "main":hash(c), "private":hash(d), "depth_before":hash(z), "depth_after":hash(u),
            "sections":hash(stream), "indices":idx.map(hash),
        });
        result["section_count"] = json!(n);
        result["same_stream"] = json!(self.private.stream == real.stream && real.stream.is_some());
        result["permutation"] = json!(exact_ids);
        result["index_bytes_ok"] = json!(index_ok);
        result["readback_bytes"] = json!(CAPACITY);
        result
    }
}

fn permutation(data: &[u8], job: u32, curves: u32) -> bool {
    let n = data.len() / 4;
    if n == 0 || n > MAX_KEYS || n != 4 * curves as usize || data.len() % 4 != 0 {
        return false;
    }
    let mut seen = vec![false; n];
    data.chunks_exact(4).all(|b| {
        let word = u32::from_le_bytes(b.try_into().unwrap());
        let id = (word & 0xff_ffff) as usize;
        word >> 24 == job && id < n && !std::mem::replace(&mut seen[id], true)
    })
}

fn compare(a: &[u8], b: &[u8], c: &[u8], d: &[u8], z: &[u8], u: &[u8]) -> Value {
    let mut changed = 0;
    let mut alpha = 0;
    let mut mismatch = 0;
    for ((pre, actual), trial) in a
        .chunks_exact(8)
        .zip(c.chunks_exact(8))
        .zip(d.chunks_exact(8))
    {
        changed += usize::from(pre[..6] != actual[..6]);
        alpha += usize::from(pre[6..] != actual[6..] || pre[6..] != trial[6..]);
        mismatch += usize::from(actual != trial);
    }
    let finite = |bytes: &[u8]| {
        bytes
            .chunks_exact(2)
            .all(|p| u16::from_le_bytes([p[0], p[1]]) & 0x7c00 != 0x7c00)
    };
    let finite_depth = |bytes: &[u8]| {
        bytes
            .chunks_exact(4)
            .all(|p| f32::from_le_bytes(p.try_into().unwrap()).is_finite())
    };
    let mut result = json!({
        "pre_equal":a==b, "depth_equal":z==u, "hdr_equal":c==d,
        "main_changed_rgb_pixels":changed, "different_pixels":mismatch,
        "alpha_changes":alpha, "finite_hdr":finite(a) && finite(b) && finite(c) && finite(d),
        "finite_depth":finite_depth(z) && finite_depth(u),
    });
    if c != d {
        result["differences"] = json!(super::super::surface_delta::compare(
            wgpu::TextureFormat::Rgba16Float,
            W,
            c,
            d
        ));
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    // Run with EO_LAB_SCALP_STUDY=pairs for the paired path, or with
    // an ABBA variant to verify that timing does not request readable depth.
    #[cfg(target_os = "macos")]
    #[test]
    fn scalp_target_metal_copy_capability_and_readback() {
        use crate::{GpuContext, GpuOptions, Targets};
        use wgpu::util::DeviceExt;
        let opt = GpuOptions::default();
        let ctx = GpuContext::new(GpuContext::create_instance(&opt), None, opt).unwrap();
        let d = &ctx.device;
        assert_eq!(ctx.info.backend, wgpu::Backend::Metal);
        super::super::validate(true).unwrap();
        let pairs = super::super::compares();
        let targets = Targets::new(d, W, H, wgpu::TextureFormat::Rgba16Float, 1);
        let z = &targets.depth;
        assert_eq!(
            z.texture().usage().contains(wgpu::TextureUsages::COPY_SRC),
            pairs || crate::city_probe::copies()
        );
        if !pairs {
            eprintln!("scalp depth comparison off, ordinary path verified");
            return;
        }
        let hdr = d
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("scalp proof color"),
                size: z.texture().size(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let stream = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&[3u32, 1, 0, 2]),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_SRC,
        });
        let indices = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&super::super::study::INDICES),
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_SRC,
        });
        let mut record = Record::default();
        record.issued(0, 0, 1, true, 24, 4);
        record.ordered(0, Some(0), &stream, None);
        let mut copy = Record {
            private: true,
            request: 1,
            ..Default::default()
        };
        copy.issued(0, 0, 1, true, 24, 4);
        copy.ordered(1, Some(0), &stream, Some(&indices));
        let mut enc = d.create_command_encoder(&Default::default());
        let (pair, dst) = Comparison::prepare(d, &mut enc, &hdr, z, copy, false).unwrap();
        for color in [&hdr, &dst] {
            let _pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.5,
                            g: 0.25,
                            b: 0.125,
                            a: 0.,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: z,
                    depth_ops: None,
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        }
        pair.finish(&mut enc, &hdr, &dst, z, &record);
        ctx.queue.submit([enc.finish()]);
        d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let q = pair.proof(&record);
        assert_eq!(q["status"], "read");
        for key in [
            "same_stream",
            "permutation",
            "index_bytes_ok",
            "pre_equal",
            "depth_equal",
            "hdr_equal",
            "finite_hdr",
            "finite_depth",
        ] {
            assert_eq!(q[key], true, "{key} {q}");
        }
        assert_eq!(q["alpha_changes"], 0);
        assert_eq!(q["main_changed_rgb_pixels"], W * H);
        assert_eq!(q["section_count"], 4);
        assert!(q["sha256"]["indices"].is_string());
        eprintln!("scalp paired attachment and order readback passed {q}");
    }

    #[test]
    fn identifies_missing_duplicate_wrong_job_and_out_of_range_sections() {
        let mut keys = [1u32, 2, 3, 0, 6, 7, 4, 5].map(|v| (6 << 24) | v);
        assert!(permutation(bytemuck::cast_slice(&keys), 6, 2));
        assert!(!permutation(bytemuck::cast_slice(&keys[..4]), 6, 2));
        assert!(!permutation(bytemuck::cast_slice(&keys), 7, 2));
        keys[6] = keys[7];
        assert!(!permutation(bytemuck::cast_slice(&keys), 6, 2));
        keys[6] = (6 << 24) | 8;
        assert!(!permutation(bytemuck::cast_slice(&keys), 6, 2));
        keys[6] = (1 << 24) | 4;
        assert!(!permutation(bytemuck::cast_slice(&keys), 6, 2));
    }

    #[test]
    fn agreement_requires_original_focus_depth_finite_values_and_visible_lighting() {
        let hdr = [0; 8];
        let mut changed = hdr;
        changed[0] = 1;
        let depth = 0.5f32.to_le_bytes();
        let a = compare(&hdr, &hdr, &changed, &changed, &depth, &depth);
        assert_eq!(a["main_changed_rgb_pixels"], 1);
        assert_eq!(a["different_pixels"], 0);
        assert_eq!(a["alpha_changes"], 0);
        assert_eq!(a["finite_depth"], true);
        assert_eq!(a["finite_hdr"], true);
        assert_eq!(a["depth_equal"], true);
        let mut bad = changed;
        bad[7] = 0x7c;
        let b = compare(
            &hdr,
            &changed,
            &bad,
            &changed,
            &f32::NAN.to_le_bytes(),
            &depth,
        );
        assert_eq!(b["pre_equal"], false);
        assert_eq!(b["different_pixels"], 1);
        assert_eq!(b["hdr_equal"], false);
        assert_eq!(b["alpha_changes"], 1);
        assert_eq!(b["depth_equal"], false);
        assert_eq!(b["finite_hdr"], false);
        assert_eq!(b["finite_depth"], false);
    }
}
