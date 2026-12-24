//! Old against new on the GPU, over the same inputs, comparing bits. The
//! production gather pipelines run with the guard, the isolated gather and
//! both screen routes; only the pass under test changes.
use crate::look::{self, ShaderFeatures};
use crate::rt_gi::{self, RtGi, RtTrace, lumen};
use crate::rt_scene::{RtGeom, RtKey, RtScene, RtSceneInit};
use crate::scene::{ObjectKind, Vertex};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;
use wgpu::{BindingResource::TextureView as T, TextureFormat as F, TextureUsages as U};

// A surface behind the camera's view, a wall that divides it beyond 2.5 m and
// a slab under it, so donors are refused by plane and by visibility.
fn scene(ctx: &crate::GpuContext, vp: Mat4) -> RtScene {
    use wgpu::BufferUsages as B;
    let (d, q) = (&ctx.device, &ctx.queue);
    let upload = |contents: &[u8], usage| {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents, usage })
    };
    let mut uniform = vec![0f32; look::LOOK_UNIFORM_BYTES / 4];
    uniform[0..4].copy_from_slice(&[0.4, 0.8, 0.4, 2.]); // key direction and light
    uniform[4..8].copy_from_slice(&[2., 1.8, 1.5, 1.]); // key colour, exposure
    uniform[16..20].copy_from_slice(&[0.75, 0.125, 0.125, 0.]); // hemi_sky
    uniform[20..24].copy_from_slice(&[0.125, 0.125, 0.75, 0.]); // hemi_ground
    let inv = look::SAMPLE_INV_VP as usize / 4;
    uniform[inv..inv + 16].copy_from_slice(&vp.inverse().to_cols_array());
    project_screen(&mut uniform, vp);
    let look_buf = upload(bytemuck::cast_slice(&uniform), B::UNIFORM);
    let vertices = [
        [-32., -32., -6.], [32., -32., -6.], [0., 32., -6.],
        [0., -32., -2.5], [0., 32., -2.5], [0., 0., -32.],
        [-32., -1.2, 0.], [32., -1.2, 0.], [0., -1.2, -32.],
    ].map(|pos| Vertex { pos, normal: 0x7f0000, color: 0xffffff });
    let vb = upload(bytemuck::cast_slice(&vertices), B::STORAGE | B::BLAS_INPUT);
    let ib = upload(bytemuck::cast_slice(&[0u32, 1, 2, 3, 4, 5, 6, 7, 8]), B::STORAGE | B::BLAS_INPUT);
    let mat = upload(&[0; 256], B::STORAGE);
    let scene = RtScene::new(d, q, RtSceneInit {
        vertex_buf: &vb, index_buf: &ib, material_buf: &mat, look_buf: &look_buf,
        kit_albedo_view: None, kit_orm_view: None, kit_normal_view: None, kit_layers: 1,
    });
    scene.add(RtKey::Cell(0, 0), vec![RtGeom {
        base_vertex: 0, first_index: 0, vertex_count: 9, index_count: 9,
        material: 0, kind: ObjectKind::Terrain as u32,
    }], Vec3::new(-32., -32., -32.), Vec3::new(32., 32., 0.));
    let mut enc = d.create_command_encoder(&Default::default());
    scene.update(&mut enc, Vec3::ZERO);
    q.submit([enc.finish()]);
    assert!(scene.live(), "a live hardware scene is required");
    scene
}

/// The screen trace projects its rays with `look.view_proj_rel`. Left zero, it
/// rejects every ray at its origin and the screen route is never compared.
fn project_screen(uniform: &mut [f32], vp: Mat4) {
    use wgpu::naga;
    // Where the field lies, read from the WGSL the trace compiles.
    let module = naga::front::wgsl::parse_str(&rt_gi::lumen_source(true, false)).expect("trace source");
    let at = module.types.iter()
        .filter(|(_, t)| t.name.as_deref() == Some("Look"))
        .find_map(|(_, t)| match &t.inner {
            naga::TypeInner::Struct { members, .. } => members.iter()
                .find(|m| m.name.as_deref() == Some("view_proj_rel")).map(|m| m.offset as usize / 4),
            _ => None,
        })
        .expect("Look.view_proj_rel");
    uniform[at..at + 16].copy_from_slice(&vp.to_cols_array());
}

/// One of two images for the prior opaque frame.
fn prior_colors(size: (u32, u32), image: u32) -> Vec<[u16; 4]> {
    (0..size.0 * size.1)
        .map(|i| [hash(i), hash(i ^ 5), hash(i ^ 9), 0].map(|h| (0x3000 + 0x800 * image + h % 0x800) as u16))
        .collect()
}

pub(crate) fn hash(mut x: u32) -> u32 {
    x = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    x = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277_803_737);
    (x >> 22) ^ x
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Surface {
    /// One wall facing the camera: every stencil is accepted.
    Flat,
    /// Axis normals by block, including tangent direction bins.
    Axes,
    /// One random normal per block.
    Blocks,
    /// A random normal per pixel.
    Noise,
    /// Depth steps and sky patches under random block normals.
    Steps,
    /// No probe is valid, so every receiver is refused.
    Refused,
}

struct Inputs {
    normals: Vec<u32>,
    depth: Vec<f32>,
}

pub(crate) fn encode_normal(n: Vec3, tag: u32) -> u32 {
    let q = |v: f32| ((v * 0.5 + 0.5) * 1023.).round().clamp(0., 1023.) as u32;
    q(n.x) | (q(n.y) << 10) | (q(n.z) << 20) | (tag << 30)
}

fn decode_normal(word: u32) -> Vec3 {
    let c = |s: u32| ((word >> s) & 1023) as f32 / 1023. * 2. - 1.;
    Vec3::new(c(0), c(10), c(20))
}

fn lp_jitter(frame: u32) -> (u32, u32) {
    let i = frame % 8;
    (i * 2, i.reverse_bits() >> 28)
}

pub(crate) fn random_normal(seed: u32) -> Vec3 {
    let z = (hash(seed) % 2001) as f32 / 1000. - 1.;
    let phi = (hash(seed ^ 0x9e37) % 6283) as f32 / 1000.;
    let r = (1. - z * z).max(0.).sqrt();
    Vec3::new(r * phi.cos(), r * phi.sin(), z)
}

fn inputs(surface: Surface, size: (u32, u32), frame: u32, vp: Mat4) -> Inputs {
    let (w, h) = size;
    let z = |dist: f32| vp.project_point3(Vec3::new(0., 0., -dist)).z;
    let jitter = lp_jitter(frame);
    let grid = (w.div_ceil(16), h.div_ceil(16));
    let mut out = Inputs { normals: vec![], depth: vec![] };
    for y in 0..h {
        for x in 0..w {
            let block = x / 24 + 64 * (y / 24);
            let n = match surface {
                Surface::Flat => Vec3::Z,
                Surface::Axes => [Vec3::X, Vec3::Y, Vec3::Z, -Vec3::X, -Vec3::Y, -Vec3::Z]
                    [(block % 6) as usize],
                Surface::Blocks | Surface::Steps => random_normal(block + 11),
                Surface::Noise => random_normal(y * w + x),
                Surface::Refused => random_normal(block + 77),
            };
            let mut tag = 1 + hash(y * w + x) % 3;
            let mut dist = 2.;
            if surface == Surface::Steps {
                dist = 1.5 + (hash(x / 20 + 97 * (y / 12)) % 8) as f32 * 0.5;
                if hash(x / 11 + 131 * (y / 11)) % 9 == 0 { tag = 0; dist = 0.; }
                // Depth without a shaded tag and a tag without depth.
                if hash(x / 7 + 17 * (y / 5)) % 23 == 0 { dist = 0.; }
            }
            if surface == Surface::Refused {
                for t in 0..grid.0 * grid.1 {
                    let p = ((t % grid.0 * 16 + jitter.0).min(w - 1), (t / grid.0 * 16 + jitter.1).min(h - 1));
                    if p == (x, y) { tag = 0; }
                }
            }
            out.normals.push(encode_normal(n, tag));
            out.depth.push(if dist > 0. { z(dist) } else { 0. });
        }
    }
    out
}

// lp_direction, for the CPU's list of the texels a receiver reads.
fn direction(i: u32) -> Vec3 {
    let uv = [(i % 8) as f32, (i / 8) as f32].map(|c| (c + 0.5) * 0.25 - 1.);
    let d = 1. - (uv[0].abs() + uv[1].abs());
    let r = 1. - d.abs();
    let phi = if r != 0. { std::f32::consts::FRAC_PI_4 * ((uv[1].abs() - uv[0].abs()) / r + 1.) } else { 0. };
    let f = r * (2. - r * r).sqrt();
    let sign = |v: f32| if v == 0. { 0. } else { v.signum() };
    Vec3::new(f * sign(uv[0]) * phi.cos().abs(), f * sign(uv[1]) * phi.sin().abs(), sign(d) * (1. - r * r))
}

/// Every probe texel some shaded receiver reads, as atlas indices.
fn read_texels(inputs: &Inputs, size: (u32, u32), frame: u32) -> Vec<bool> {
    let (w, h) = size;
    let half = (w / 2, h / 2);
    let grid = (w.div_ceil(16), h.div_ceil(16));
    let jitter = lp_jitter(frame);
    let width = grid.0 * 8;
    let mut read = vec![false; (width * grid.1 * 8) as usize];
    for hy in 0..half.1 {
        for hx in 0..half.0 {
            let p = ((hx * 2).min(w - 1), (hy * 2).min(h - 1));
            let word = inputs.normals[(p.1 * w + p.0) as usize];
            if word >> 30 == 0 { continue; }
            let n = decode_normal(word).normalize();
            let coord = (p.0.max(jitter.0) - jitter.0, p.1.max(jitter.1) - jitter.1);
            let base = ((coord.0 / 16).min(grid.0 - 1), (coord.1 / 16).min(grid.1 - 1));
            for t in 0..4 {
                let tile = ((base.0 + t % 2).min(grid.0 - 1), (base.1 + t / 2).min(grid.1 - 1));
                for i in 0..64 {
                    if direction(i).dot(n) > 1e-5 {
                        read[((tile.1 * 8 + i / 8) * width + tile.0 * 8 + i % 8) as usize] = true;
                    }
                }
            }
        }
    }
    read
}

pub(crate) fn read_texture(ctx: &crate::GpuContext, view: &wgpu::TextureView) -> Vec<u8> {
    let tex = view.texture();
    let size = tex.size();
    let row = size.width * tex.format().block_copy_size(None).unwrap();
    let padded = row.next_multiple_of(256);
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: u64::from(padded * size.height), mapped_at_creation: false,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(tex.as_image_copy(), wgpu::TexelCopyBufferInfo {
        buffer: &buf,
        layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: None },
    }, size);
    ctx.queue.submit([enc.finish()]);
    crate::read_mapped(ctx, &buf).unwrap().chunks(padded as usize)
        .flat_map(|r| r[..row as usize].to_vec()).collect()
}

pub(crate) fn write_texture(q: &wgpu::Queue, view: &wgpu::TextureView, bytes: &[u8]) {
    let tex = view.texture();
    let row = tex.width() * tex.format().block_copy_size(None).unwrap_or(4);
    q.write_texture(tex.as_image_copy(), bytes, wgpu::TexelCopyBufferLayout {
        offset: 0, bytes_per_row: Some(row), rows_per_image: None,
    }, tex.size());
}

// Per-pixel depth, which the compute passes can only read from an attachment.
pub(crate) fn draw_depth(ctx: &crate::GpuContext, depth: &wgpu::TextureView, values: &[f32]) {
    let d = &ctx.device;
    let source = rt_gi::target(d, "depth values", (depth.texture().width(), depth.texture().height()), F::R32Float, U::COPY_DST);
    write_texture(&ctx.queue, &source, bytemuck::cast_slice(values));
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(r#"
@group(0) @binding(0) var values: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2. - 1., 0., 1.);
}
@fragment fn fs(@builtin(position) p: vec4f) -> @builtin(frag_depth) f32 {
    return textureLoad(values, vec2i(p.xy), 0).x;
}"#.into()),
    });
    let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None, layout: None,
        vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), buffers: &[], compilation_options: Default::default() },
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), targets: &[], compilation_options: Default::default() }),
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: crate::DEPTH_FORMAT, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: Default::default(), bias: Default::default(),
        }),
        multisample: Default::default(), multiview_mask: None, cache: None,
    });
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None, layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: T(&source) }],
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None, color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth, stencil_ops: None,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.), store: wgpu::StoreOp::Store }),
            }),
            timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
    ctx.queue.submit([enc.finish()]);
}

/// Every texture a later pass reads from the integrate dispatch.
struct Outputs {
    gather: Vec<u8>,
    geometry: Vec<u8>,
    angular: Vec<u8>,
    support: Vec<u8>,
}

impl Outputs {
    fn assert_same(&self, other: &Self, half: (u32, u32), case: &str) {
        for (name, a, b) in [
            ("gather", &self.gather, &other.gather),
            ("geometry", &self.geometry, &other.geometry),
            ("angular", &self.angular, &other.angular),
            ("support", &self.support, &other.support),
        ] {
            assert_eq!(a.len(), b.len());
            let texel = a.len() / (half.0 * half.1) as usize;
            let differ: Vec<usize> = (0..a.len() / texel)
                .filter(|&i| a[i * texel..(i + 1) * texel] != b[i * texel..(i + 1) * texel])
                .collect();
            assert!(differ.is_empty(), "{case}: {name} differs at {} receivers, first {:?}",
                differ.len(), differ.first().map(|&i| (i as u32 % half.0, i as u32 / half.0)));
        }
    }

    /// Receivers with no transferable stencil (their packed key is zero)
    /// that wrote a result: exactly the isolated gather's receivers.
    fn refused(&self) -> (usize, usize) {
        let key = self.support.chunks(8).map(|t| f32::from_le_bytes(t[..4].try_into().unwrap()));
        let shaded = self.geometry.chunks(16).map(|t| f32::from_le_bytes(t[12..].try_into().unwrap()) >= 0.);
        key.zip(shaded).fold((0, 0), |(r, n), (k, s)| (r + usize::from(s && k == 0.), n + usize::from(s)))
    }
}

struct View<'a> {
    ctx: &'a crate::GpuContext,
    gi: &'a RtGi,
    bg: &'a wgpu::BindGroup,
    size: (u32, u32),
    eye: Vec3,
    half: (u32, u32),
    probes: lumen::Targets,
    gn: wgpu::TextureView,
    depth: wgpu::TextureView,
    hdr: wgpu::TextureView,
    prior: wgpu::TextureView,
    frame: wgpu::BindGroup,
    outputs: [wgpu::TextureView; 4],
    receiver: wgpu::BindGroup,
}

impl<'a> View<'a> {
    /// The inputs of one view, with a real closest-depth pyramid and prior
    /// opaque colour so the screen route can accept.
    fn new(ctx: &'a crate::GpuContext, scene: &'a RtScene, gi: &'a RtGi, size: (u32, u32), inputs: &Inputs) -> Self {
        Self::bound(ctx, scene, scene.bind_group(), gi, size, inputs)
    }

    /// `new` with the traced scene bound at `bg`.
    fn bound(ctx: &'a crate::GpuContext, scene: &'a RtScene, bg: &'a wgpu::BindGroup, gi: &'a RtGi,
        size: (u32, u32), inputs: &Inputs) -> Self {
        let (d, q) = (&ctx.device, &ctx.queue);
        let half = (size.0 / 2, size.1 / 2);
        let probes = gi.probes.as_ref().unwrap().targets(d, size);
        let gn = rt_gi::target(d, "packed normal", size, F::Rgb10a2Unorm, U::COPY_DST);
        write_texture(q, &gn, bytemuck::cast_slice(&inputs.normals));
        let finish = rt_gi::target(d, "finish", size, F::Rgba8Unorm, U::COPY_DST);
        let rough: Vec<u32> = (0..size.0 * size.1).map(hash).collect();
        write_texture(q, &finish, bytemuck::cast_slice(&rough));
        let depth = rt_gi::target(d, "depth", size, crate::DEPTH_FORMAT, U::RENDER_ATTACHMENT);
        draw_depth(ctx, &depth, &inputs.depth);
        let hdr = rt_gi::target(d, "prior opaque", size, look::HDR_FORMAT, U::COPY_DST);
        write_texture(q, &hdr, bytemuck::cast_slice(&prior_colors(size, 0)));
        let depths = lumen::screen::Depths::new(d);
        let mut enc = d.create_command_encoder(&Default::default());
        depths.encode(&mut enc, &depth, size, None, None, None);
        depths.capture_opaque(&mut enc, &hdr);
        let screen = depths.encode(&mut enc, &depth, size, None, None, None);
        q.submit([enc.finish()]);
        let prior = screen.prior_opaque().expect("a prior opaque frame");
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let mut entries = vec![
            entry(0, gi.trace_buf.as_entire_binding()), entry(1, T(&depth)), entry(2, T(&gn)),
            entry(3, T(&finish)), entry(4, T(&prior)),
        ];
        entries.extend(screen.entries(5));
        let frame = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &gi.bgl_frame, entries: &entries });
        let outputs = [
            ("GI sample", rt_gi::GI_FORMAT),
            ("GI geometry", rt_gi::G_FORMAT),
            ("GI angular", F::Rgba32Float),
            ("GI support", F::Rg32Float),
        ].map(|(label, format)| rt_gi::target(d, label, half, format, U::STORAGE_BINDING | U::COPY_DST));
        let receiver = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &gi.bgl_trace,
            entries: &[
                entry(0, T(&probes.atlas)), entry(4, T(&outputs[0])), entry(5, T(&outputs[1])),
                entry(6, T(&outputs[2])), entry(13, T(&outputs[3])),
            ],
        });
        Self { ctx, gi, bg, size, eye: Vec3::ZERO, half, probes, gn, depth, hdr, prior, frame, outputs, receiver }
    }

    /// Whether an accepted screen hit reaches `output`: only an accepted hit
    /// reads the prior opaque image, so another image then changes the bits.
    /// `output` must be a whole run of the pass. The first image is put back.
    fn screen_reaches(&self, output: impl Fn() -> Vec<u8>) -> bool {
        let first = output();
        write_texture(&self.ctx.queue, &self.prior, bytemuck::cast_slice(&prior_colors(self.size, 1)));
        let second = output();
        write_texture(&self.ctx.queue, &self.prior, bytemuck::cast_slice(&prior_colors(self.size, 0)));
        first != second
    }

    fn set_frame(&self, vp: Mat4, frame: u32) {
        let c = self.gi.config;
        // `vp` projects from the eye; the trace gives these two world positions, as `RtGi`
        // sets them. From another eye the screen's history check would refuse every hit.
        let world = (vp * Mat4::from_translation(-self.eye)).to_cols_array_2d();
        let trace = RtTrace {
            cam: [self.eye.x, self.eye.y, self.eye.z, frame as f32], fwd: [0., 0., -1., c.reach_m],
            cur_vp: world, prev_vp: world,
            prev_cam: [self.eye.x, self.eye.y, self.eye.z, 1.], prev_fwd: [0., 0., -1., 0.],
            params: [c.origin_m, c.origin_per_m, c.hit_sky, c.max_frames],
            fade: [c.fade_start_m, c.fade_end_m, c.normal_power, c.plane_m],
            size: [self.half.0, self.half.1, self.size.0, self.size.1],
            jitter: [0.5, 0.5, 0.0, 0.0],
        };
        self.ctx.queue.write_buffer(&self.gi.trace_buf, 0, bytemuck::bytes_of(&trace));
    }

    fn trace(&self, pipeline: &wgpu::ComputePipeline) -> Vec<u8> {
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, self.bg, &[]);
            pass.set_bind_group(1, &self.frame, &[]);
            pass.set_bind_group(2, &self.probes.trace, &[]);
            pass.dispatch_workgroups(self.size.0.div_ceil(16), self.size.1.div_ceil(16), 1);
        }
        self.ctx.queue.submit([enc.finish()]);
        read_texture(self.ctx, &self.probes.atlas)
    }

    /// Clear the outputs, run one integrate variant and read every output.
    fn integrate(&self, run: impl FnOnce(&mut wgpu::CommandEncoder)) -> Outputs {
        for view in &self.outputs {
            let tex = view.texture();
            let bytes = tex.width() * tex.height() * tex.format().block_copy_size(None).unwrap();
            write_texture(&self.ctx.queue, view, &vec![0; bytes as usize]);
        }
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        run(&mut enc);
        self.ctx.queue.submit([enc.finish()]);
        let [gather, geometry, angular, support] =
            std::array::from_fn(|i| read_texture(self.ctx, &self.outputs[i]));
        Outputs { gather, geometry, angular, support }
    }

    /// The split pass, and the length of its list and its group count.
    fn split(&self) -> (Outputs, u32, u32) {
        let list = self.gi.fallback_list.as_ref().expect("fallback list");
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let entries = std::array::from_fn(|_| vec![
            entry(0, T(&self.probes.atlas)), entry(4, T(&self.outputs[0])), entry(5, T(&self.outputs[1])),
            entry(6, T(&self.outputs[2])), entry(13, T(&self.outputs[3])),
        ]);
        let targets = list.targets(&self.ctx.device, self.half, &entries, self.views(), self.size).unwrap();
        let out = self.integrate(|enc| {
            list.reset(enc, &targets);
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, self.bg, &[]);
                pass.set_bind_group(1, &self.frame, &[]);
                list.dispatch(&mut pass, &targets, 0, (self.half.0.div_ceil(8), self.half.1.div_ceil(8)));
            }
            list.observe(enc, &targets, self.half);
        });
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        let count = list.observe(&mut enc, &targets, self.half).expect("a count read back");
        self.ctx.queue.submit([enc.finish()]);
        (out, count, targets.group_count(self.ctx))
    }

    /// The integrate outputs by view, as `RtGi` keeps them for the waves.
    fn views(&self) -> [Vec<(u32, wgpu::TextureView)>; 2] {
        std::array::from_fn(|_| [(0, &self.probes.atlas), (4, &self.outputs[0]), (5, &self.outputs[1]),
            (6, &self.outputs[2]), (13, &self.outputs[3])].map(|(b, v)| (b, v.clone())).to_vec())
    }

    fn original(&self) -> Outputs {
        self.integrate(|enc| {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.gi.trace);
            pass.set_bind_group(0, self.bg, &[]);
            pass.set_bind_group(1, &self.frame, &[]);
            pass.set_bind_group(2, &self.receiver, &[]);
            pass.dispatch_workgroups(self.half.0.div_ceil(8), self.half.1.div_ceil(8), 1);
        })
    }
}

/// Run `body` with the production launch configuration and both experiments built.
fn production(body: impl Fn(&crate::GpuContext, &RtScene, &RtGi, Mat4, Mat4)) {
    let Some(ctx) = crate::rt_scene::test_context() else { return };
    let features = ShaderFeatures {
        rt_gi: true, rt_refine: true, surface_lighting: true, enclosed_light: true, ..ShaderFeatures::NONE
    };
    let mut camera = crate::camera::Camera::new(Vec3::ZERO, 0., 0., 1.6);
    let wide = camera.view_proj_rel();
    // So narrow that a 16 pixel step is far inside the plane test for any
    // normal: accepted stencils with normals in every direction.
    camera.fov_y_deg = 0.4;
    let narrow = camera.view_proj_rel();
    look::with_shader_features(features, || {
        rt_gi::with_lumen_screen_probes(true, || rt_gi::with_lumen_probe_visibility(true, || {
            rt_gi::with_rt_screen_trace(true, || rt_gi::with_lumen_screen_trace(true, || {
                rt_gi::with_lumen_surface_cache(false, || rt_gi::with_lumen_radiosity(false, || {
                    lumen::isolated::with_test_samples(true, || {
                        lumen::speed::with_test_experiments(true, || {
                            let scenes = [wide, narrow].map(|vp| scene(&ctx, vp));
                            for (vp, scene) in [wide, narrow].into_iter().zip(&scenes) {
                                let gi = RtGi::new(&ctx.device, &ctx.queue, scene);
                                assert!(gi.lumen_probe_visibility_active());
                                assert!(gi.lumen_isolated_gather_active());
                                body(&ctx, scene, &gi, vp, narrow);
                            }
                        })
                    })
                }))
            }))
        }))
    });
}

const SURFACES: [Surface; 6] =
    [Surface::Flat, Surface::Axes, Surface::Blocks, Surface::Noise, Surface::Steps, Surface::Refused];
/// An even size and one whose last probe tile and half-resolution row are partial.
const SIZES: [(u32, u32); 2] = [(64, 48), (101, 67)];

#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_probe_cull_matches_every_read_texel_and_receiver_gpu() {
    production(|ctx, scene, gi, vp, narrow| {
        let pass = gi.probes.as_ref().unwrap();
        let culled = pass.culled.as_ref().expect("culled trace");
        let fov = if vp == narrow { "narrow" } else { "wide" };
        let (mut skipped, mut traced, mut accepted) = (0, 0, 0);
        let (mut flat_zero, mut flat_texels) = (0, 0);
        let mut screened = 0;
        for size in SIZES {
            for surface in SURFACES {
                for frame in 0..8 {
                    let case = format!("{fov} {surface:?} {size:?} frame {frame}");
                    let inputs = inputs(surface, size, frame, vp);
                    let view = View::new(ctx, scene, gi, size, &inputs);
                    view.set_frame(vp, frame);
                    screened += usize::from(view.screen_reaches(|| view.trace(&pass.trace)));
                    let before = view.trace(&pass.trace);
                    let old = view.original();
                    let after = view.trace(culled);
                    let new = view.original();
                    let read = read_texels(&inputs, size, frame);
                    assert_eq!(read.len() * 8, before.len());
                    for (i, (a, b)) in before.chunks(8).zip(after.chunks(8)).enumerate() {
                        if a == b {
                            traced += 1;
                        } else {
                            assert!(!read[i], "{case}: a read texel {i} changed: {a:?} {b:?}");
                            assert_eq!(b, [0; 8], "{case}: skipped texel {i}");
                            skipped += 1;
                        }
                    }
                    old.assert_same(&new, view.half, &case);
                    if surface == Surface::Flat {
                        flat_zero += after.chunks(8).filter(|t| t.iter().all(|&b| b == 0)).count();
                        flat_texels += after.len() / 8;
                    }
                    let (refused, shaded) = old.refused();
                    accepted += shaded - refused;
                }
            }
        }
        eprintln!("probe cull {fov}: {skipped} texels skipped, {traced} unchanged, {accepted} accepted receivers; flat wall atlas {flat_zero} of {flat_texels} zero");
        assert!(flat_zero * 3 > flat_texels, "one normal leaves about half the sphere unread");
        eprintln!("probe cull {fov}: {screened} views where the screen answered a probe ray");
        assert!(skipped > 0 && accepted > 0, "the test must exercise both sides");
        assert!(screened > 0, "no probe ray accepted a screen hit");
    });
}

#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_fallback_list_matches_every_receiver_gpu() {
    production(|ctx, scene, gi, vp, narrow| {
        let pass = gi.probes.as_ref().unwrap();
        let culled = pass.culled.as_ref().expect("culled trace");
        let fov = if vp == narrow { "narrow" } else { "wide" };
        let (mut none, mut all, mut mixed, mut moved) = (0, 0, 0, 0);
        let mut screened = 0;
        for size in SIZES {
            for surface in SURFACES {
                for frame in 0..8 {
                    let case = format!("{fov} {surface:?} {size:?} frame {frame}");
                    let inputs = inputs(surface, size, frame, vp);
                    let view = View::new(ctx, scene, gi, size, &inputs);
                    view.set_frame(vp, frame);
                    view.trace(&pass.trace);
                    // Over one atlas, only the listed receivers' own rays read the image
                    // again: count the views with a refused receiver that does.
                    let listed = view.original().refused().0 > 0;
                    screened += usize::from(listed && view.screen_reaches(|| view.original().gather));
                    let old = view.original();
                    let (new, count, groups) = view.split();
                    old.assert_same(&new, view.half, &case);
                    let (refused, shaded) = old.refused();
                    assert_eq!(count as usize, refused, "{case}: listed receivers");
                    assert_eq!(groups, count.div_ceil(64), "{case}: indirect groups");
                    // Both experiments together.
                    view.trace(culled);
                    let (both, ..) = view.split();
                    old.assert_same(&both, view.half, &format!("{case} with probe cull"));
                    none += usize::from(refused == 0 && shaded > 0);
                    all += usize::from(refused == shaded && shaded > 0);
                    mixed += usize::from(refused > 0 && refused < shaded);
                    moved += refused;
                }
            }
        }
        eprintln!("fallback list {fov}: views with none refused {none}, all {all}, mixed {mixed}; {moved} receivers moved; {screened} views where the screen answered a listed receiver");
        assert!(screened > 0, "no listed receiver accepted a screen hit");
        if vp == narrow {
            assert!(none > 0, "a view with no refused receiver");
        }
        assert!(all > 0 && mixed > 0 && moved > 0);
    });
}

#[path = "waves_tests.rs"]
pub(crate) mod waves;
