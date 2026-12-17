//! two-phase hierarchical-Z occlusion culling.
//!
//! Frame order with occlusion on (`Renderer::encode_with_ids`):
//!
//! 1. **Early cull** (`cull.wgsl` `cull`): LOD + frustum as before, but only
//!    the opaque objects that passed the occlusion test LAST frame
//!    (`visible_last[i] == 1`) are appended, to the opaque list.
//! 2. **Early city pass**: those objects, depth stored.
//! 3. **Pyramid** (`occlusion_hzb.wgsl`): the early depth reduced to a
//!    hierarchical Z (farthest depth per texel), one dispatch per level.
//! 4. **Late cull** (`cull_late`): every object in the frustum is tested
//!    against the pyramid (`occlusion.wgsl`); the result is written as next
//!    frame's early set. What is visible and was not drawn early (newly
//!    visible, or glass) is appended to the late opaque / transparent lists.
//! 5. **Late city pass**: the late opaque list, the sky, the glass.
//!
//! An object that becomes visible is drawn in the same frame by the late
//! pass (no frame of popping). The test is conservative: an object is culled
//! only when its nearest point lies behind the farthest depth the early pass
//! drew over every pixel its screen rectangle can touch; that depth is part
//! of the final image, so the object would have failed the depth test on
//! every one of those pixels. The early depth is a subset of the final
//! depth, so the late test can only keep too much, never too little.
//!
//! Requires the compacted lists (`MULTI_DRAW_INDIRECT_COUNT`, or its
//! emulation, `counted`); without them the renderer draws as before (one
//! pass, no occlusion).

use std::sync::Mutex;

pub const HZB_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// The pyramid test as WGSL (needs a `texture_2d<f32>` global named `hzb`):
/// `hzb_occluded(min, max, view_proj, screen_px) -> bool`. For other culls
/// (moving agents) that run after `Renderer` built the pyramid.
pub const OCCLUSION_WGSL: crate::shader_src::WgslSrc = crate::shader_src::WgslSrc(|| crate::wgsl!("occlusion.wgsl"));

fn hzb_source(msaa: bool) -> String {
    let src = crate::wgsl!("occlusion_hzb.wgsl");
    let (keep, drop) = if msaa { ("msaa", "single") } else { ("single", "msaa") };
    let mut out = String::new();
    let mut skipping = false;
    for line in src.lines() {
        let t = line.trim();
        if t == format!("#ifdef_{drop}") {
            skipping = true;
            continue;
        }
        if t == format!("#endif_{drop}") {
            skipping = false;
            continue;
        }
        if t == format!("#ifdef_{keep}") || t == format!("#endif_{keep}") {
            continue;
        }
        if !skipping {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// The pyramid for one depth target.
struct Hzb {
    depth: wgpu::TextureView,
    view: wgpu::TextureView,
    dims: Vec<(u32, u32)>,
    info: wgpu::Buffer,
    alloc: (u32, u32),
    active: (u32, u32),
    first_bg: wgpu::BindGroup,
    down_bgs: Vec<wgpu::BindGroup>,
    /// The chained dispatches: (from the depth, bind group, workgroups).
    chains: Vec<(bool, wgpu::BindGroup, (u32, u32))>,
    late_bg: wgpu::BindGroup,
    bytes: u64,
}

/// The pyramid's levels grouped into dispatches of up to four: a chain's next
/// level is added only while the level before it is at least 2 x 2 (its 2 x 2
/// reads stay inside it, as one dispatch a level reads them).
fn hzb_chains(dims: &[(u32, u32)]) -> Vec<std::ops::Range<usize>> {
    let mut out = vec![];
    let mut s = 0;
    while s < dims.len() {
        let mut e = s + 1;
        while e < dims.len() && e - s < 4 && dims[e - 1].0 >= 2 && dims[e - 1].1 >= 2 {
            e += 1;
        }
        out.push(s..e);
        s = e;
    }
    out
}

pub struct OcclusionGpu {
    /// One u32 per object: passed the occlusion test last frame.
    pub vis_buf: wgpu::Buffer,
    first_pipeline: wgpu::ComputePipeline,
    down_pipeline: wgpu::ComputePipeline,
    first_bgl: wgpu::BindGroupLayout,
    down_bgl: wgpu::BindGroupLayout,
    /// Up to four levels a dispatch (`hzb_first4`, `hzb_down4`).
    first4_pipeline: wgpu::ComputePipeline,
    down4_pipeline: wgpu::ComputePipeline,
    first4_bgl: wgpu::BindGroupLayout,
    down4_bgl: wgpu::BindGroupLayout,
    /// The outputs past a chain's last level.
    stand_in: wgpu::TextureView,
    /// Group 1 of `cull_late` (and of any other cull using the pyramid): binding 0, the pyramid.
    pub late_bgl: wgpu::BindGroupLayout,
    msaa: bool,
    hzb: Mutex<Option<Hzb>>,
    device: wgpu::Device,
    /// Times the flags were forgotten (`reset`): the count emulation's late
    /// lists keep their floor in the frame after one (counted.rs `ViewStep`).
    resets: std::sync::atomic::AtomicU64,
}

impl OcclusionGpu {
    pub fn new(device: &wgpu::Device, object_count: u32, sample_count: u32) -> Self {
        let msaa = sample_count > 1;
        let vis_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("occlusion-visible-last"),
            size: (object_count.max(1) as u64 * 4).next_multiple_of(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cs = wgpu::ShaderStages::COMPUTE;
        let storage_out = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: cs,
            ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: HZB_FORMAT, view_dimension: wgpu::TextureViewDimension::D2 },
            count: None,
        };
        let float_tex = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: cs,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let first_info_entry = wgpu::BindGroupLayoutEntry {
            binding: 4,
            visibility: cs,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let first_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hzb-first-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: if msaa { 2 } else { 0 },
                    visibility: cs,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: msaa },
                    count: None,
                },
                storage_out,
                first_info_entry,
            ],
        });
        let down_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("hzb-down-bgl"), entries: &[float_tex(3), storage_out] });
        let info_entry = wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: cs,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let late_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("hzb-test-bgl"), entries: &[float_tex(0), info_entry] });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("occlusion_hzb.wgsl"),
            source: wgpu::ShaderSource::Wgsl(hzb_source(msaa).into()),
        });
        let pipeline = |entry: &str, bgl: &wgpu::BindGroupLayout| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(entry), bind_group_layouts: &[Some(bgl)], immediate_size: 0 });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let first_pipeline = pipeline("hzb_first", &first_bgl);
        let down_pipeline = pipeline("hzb_down", &down_bgl);
        // up to four levels a dispatch: the same layouts plus three more level outputs.
        let extra = |binding| wgpu::BindGroupLayoutEntry { binding, ..storage_out };
        let first4_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hzb-first4-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: if msaa { 2 } else { 0 },
                    visibility: cs,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: msaa },
                    count: None,
                },
                storage_out,
                first_info_entry,
                extra(5),
                extra(6),
                extra(7),
            ],
        });
        let down4_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("hzb-down4-bgl"), entries: &[float_tex(3), storage_out, extra(5), extra(6), extra(7)] });
        let first4_pipeline = pipeline("hzb_first4", &first4_bgl);
        let down4_pipeline = pipeline("hzb_down4", &down4_bgl);
        let stand_in = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("hzb-stand-in"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HZB_FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        Self {
            vis_buf,
            first_pipeline,
            down_pipeline,
            first_bgl,
            down_bgl,
            first4_pipeline,
            down4_pipeline,
            first4_bgl,
            down4_bgl,
            stand_in,
            late_bgl,
            msaa,
            hzb: Mutex::new(None),
            device: device.clone(),
            resets: Default::default(),
        }
    }

    /// Make the pyramid for `depth` unless it exists (first frame, or the
    /// depth target changed: a resize). Nothing is created per frame.
    fn ensure(&self, depth: &wgpu::TextureView) {
        let mut g = self.hzb.lock().unwrap();
        if g.as_ref().is_some_and(|h| h.depth == *depth) {
            return;
        }
        let d = &self.device;
        let (w, h) = (depth.texture().width(), depth.texture().height());
        let w0 = w.div_ceil(2).max(1).next_power_of_two();
        let h0 = h.div_ceil(2).max(1).next_power_of_two();
        let mips = w0.max(h0).ilog2() + 1;
        let tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("occlusion-hzb"),
            size: wgpu::Extent3d { width: w0, height: h0, depth_or_array_layers: 1 },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HZB_FORMAT,
            // (tests) read back to compare the chained build with one dispatch a level
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING | if cfg!(test) { wgpu::TextureUsages::COPY_SRC } else { wgpu::TextureUsages::empty() },
            view_formats: &[],
        });
        let level = |m: u32| tex.create_view(&wgpu::TextureViewDescriptor { base_mip_level: m, mip_level_count: Some(1), ..Default::default() });
        let levels: Vec<wgpu::TextureView> = (0..mips).map(level).collect();
        let dims: Vec<(u32, u32)> = (0..mips).map(|m| ((w0 >> m).max(1), (h0 >> m).max(1))).collect();
        // The active depth size (defaults to full target size; updated in-place via `set_active_size` under DRS).
        let info = wgpu::util::DeviceExt::create_buffer_init(
            d,
            &wgpu::util::BufferInitDescriptor {
                label: Some("hzb-info"),
                contents: bytemuck::cast_slice(&[w as f32, h as f32, w0 as f32, h0 as f32]),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            },
        );
        let first_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hzb-first-bg"),
            layout: &self.first_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: if self.msaa { 2 } else { 0 }, resource: wgpu::BindingResource::TextureView(depth) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&levels[0]) },
                wgpu::BindGroupEntry { binding: 4, resource: info.as_entire_binding() },
            ],
        });
        let down_bgs = (1..mips as usize)
            .map(|m| {
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("hzb-down-bg"),
                    layout: &self.down_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&levels[m - 1]) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&levels[m]) },
                    ],
                })
            })
            .collect();
        let chains = hzb_chains(&dims)
            .into_iter()
            .map(|r| {
                let out = |j: usize| wgpu::BindingResource::TextureView(if r.start + j < r.end { &levels[r.start + j] } else { &self.stand_in });
                let mut entries = vec![
                    wgpu::BindGroupEntry { binding: 1, resource: out(0) },
                    wgpu::BindGroupEntry { binding: 5, resource: out(1) },
                    wgpu::BindGroupEntry { binding: 6, resource: out(2) },
                    wgpu::BindGroupEntry { binding: 7, resource: out(3) },
                ];
                let first = r.start == 0;
                if first {
                    entries.push(wgpu::BindGroupEntry { binding: if self.msaa { 2 } else { 0 }, resource: wgpu::BindingResource::TextureView(depth) });
                    entries.push(wgpu::BindGroupEntry { binding: 4, resource: info.as_entire_binding() });
                } else {
                    entries.push(wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&levels[r.start - 1]) });
                }
                let bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("hzb-chain-bg"), layout: if first { &self.first4_bgl } else { &self.down4_bgl }, entries: &entries });
                let (x, y) = dims[r.start];
                (first, bg, (x.div_ceil(8), y.div_ceil(8)))
            })
            .collect();
        let view = tex.create_view(&Default::default());
        let late_bg =d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hzb-test-bg"),
            layout: &self.late_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: info.as_entire_binding() },
            ],
        });
        let bytes = dims.iter().map(|(x, y)| *x as u64 * *y as u64 * 4).sum::<u64>() + 16;
        *g = Some(Hzb { depth: depth.clone(), view, dims, info, alloc: (w, h), active: (w, h), first_bg, down_bgs, chains, late_bg, bytes });
    }

    /// Update the active DRS sub-rectangle for `depth` without reallocating the pyramid or any bind group.
    pub fn set_active_size(&self, queue: &wgpu::Queue, depth: &wgpu::TextureView, active: (u32, u32)) {
        self.ensure(depth);
        let mut g = self.hzb.lock().unwrap();
        let h = g.as_mut().unwrap();
        let aw = active.0.clamp(1, h.alloc.0.max(1));
        let ah = active.1.clamp(1, h.alloc.1.max(1));
        if h.active != (aw, ah) {
            let (w0, h0) = h.dims[0];
            queue.write_buffer(&h.info, 0, bytemuck::cast_slice(&[aw as f32, ah as f32, w0 as f32, h0 as f32]));
            h.active = (aw, ah);
        }
    }

    /// Build the pyramid from `depth` (inside an open compute pass), then run
    /// `then` with the pyramid's test bind group (the late cull).
    pub fn build(&self, pass: &mut wgpu::ComputePass<'_>, depth: &wgpu::TextureView, then: impl FnOnce(&mut wgpu::ComputePass<'_>, &wgpu::BindGroup)) {
        // (lab toggle `hzb_chain`, default off) up to four levels a dispatch.
        self.build_with(pass, depth, crate::lab::toggle_bool("hzb_chain", false), then)
    }

    fn build_with(&self, pass: &mut wgpu::ComputePass<'_>, depth: &wgpu::TextureView, chained: bool, then: impl FnOnce(&mut wgpu::ComputePass<'_>, &wgpu::BindGroup)) {
        self.ensure(depth);
        let g = self.hzb.lock().unwrap();
        let h = g.as_ref().unwrap();
        if chained {
            // up to four levels a dispatch: the same texels, fewer barriers.
            for (first, bg, (x, y)) in &h.chains {
                pass.set_pipeline(if *first { &self.first4_pipeline } else { &self.down4_pipeline });
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(*x, *y, 1);
            }
            then(pass, &h.late_bg);
            return;
        }
        pass.set_pipeline(&self.first_pipeline);
        pass.set_bind_group(0, &h.first_bg, &[]);
        pass.dispatch_workgroups(h.dims[0].0.div_ceil(8), h.dims[0].1.div_ceil(8), 1);
        pass.set_pipeline(&self.down_pipeline);
        for (m, bg) in h.down_bgs.iter().enumerate() {
            let (x, y) = h.dims[m + 1];
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(x.div_ceil(8), y.div_ceil(8), 1);
        }
        then(pass, &h.late_bg);
    }

    /// The pyramid (all levels) of the last depth target, for other culls.
    pub fn hzb_view(&self) -> Option<wgpu::TextureView> {
        self.hzb.lock().unwrap().as_ref().map(|h| h.view.clone())
    }

    /// GPU bytes: the per-object flags and the pyramid (once it exists).
    pub fn bytes(&self) -> u64 {
        self.vis_buf.size() + self.hzb.lock().unwrap().as_ref().map(|h| h.bytes).unwrap_or(0)
    }

    /// Forget last frame's visibility (every object goes through the late test).
    pub fn reset(&self, queue: &wgpu::Queue) {
        let zeros = vec![0u8; self.vis_buf.size() as usize];
        queue.write_buffer(&self.vis_buf, 0, &zeros);
        self.resets.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Times the flags were forgotten so far.
    pub fn resets(&self) -> u64 {
        self.resets.load(std::sync::atomic::Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;

    fn validate_wgsl_msl(label: &str, src: &str) {
        let m = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{label}: WGSL parse error:\n{}", e.emit_to_string(src)));
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&m)
        .unwrap_or_else(|e| panic!("{label}: WGSL validation error:\n{}", e.emit_to_string(src)));
        #[cfg(target_os = "macos")]
        {
            let opts = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
            naga::back::msl::write_string(&m, &info, &opts, &naga::back::msl::PipelineOptions::default())
                .unwrap_or_else(|e| panic!("{label}: MSL 2.4 failed: {e}"));
        }
        let _ = info;
    }

    /// The chained build (`hzb_chain`: up to four levels a dispatch) writes the same bytes in
    /// every level as one dispatch a level, over a depth of hashed values (and some 0 and 1).
    #[test]
    fn hzb_chain_matches_one_dispatch_a_level_on_the_gpu() {
        let opts = crate::GpuOptions::default();
        let ctx = match crate::GpuContext::new(crate::GpuContext::create_instance(&opts), None, opts) {
            Ok(ctx) => ctx,
            Err(e) if e.to_string().contains("no GPU adapter") => {
                eprintln!("SKIP hzb chain GPU test: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        let d = &ctx.device;
        let src = "
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}
fn h(x: u32) -> u32 { var v = x * 747796405u + 2891336453u; v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u; return (v >> 22u) ^ v; }
@fragment fn fs(@builtin(position) p: vec4<f32>) -> @builtin(frag_depth) f32 {
    let k = h(u32(p.x) * 7919u + u32(p.y) * 104729u);
    if (k % 11u == 0u) { return 0.0; }
    if (k % 13u == 0u) { return 1.0; }
    return f32(k >> 8u) / 16777216.0;
}";
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("hzb-test-depth"), source: wgpu::ShaderSource::Wgsl(src.into()) });
        let pipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hzb-test-depth"),
            layout: None,
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState { format: crate::DEPTH_FORMAT, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Always), stencil: Default::default(), bias: Default::default() }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[] }),
            multiview_mask: None,
            cache: None,
        });
        for (w, h) in [(1920u32, 1080u32), (1366, 767), (333, 1000)] {
            let depth = d.create_texture(&wgpu::TextureDescriptor {
                label: Some("hzb-test-depth"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let dv = depth.create_view(&Default::default());
            let mut levels_of = |chained: bool| -> Vec<Vec<u8>> {
                let occ = OcclusionGpu::new(d, 1, 1);
                let mut enc = d.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: None,
                        color_attachments: &[],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &dv, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.5), store: wgpu::StoreOp::Store }), stencil_ops: None }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_pipeline(&pipe);
                    pass.draw(0..3, 0..1);
                }
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    occ.build_with(&mut pass, &dv, chained, |_, _| {});
                }
                let g = occ.hzb.lock().unwrap();
                let hz = g.as_ref().unwrap();
                let tex = hz.view.texture();
                let mut bufs = vec![];
                for (m, &(lw, lh)) in hz.dims.iter().enumerate() {
                    let row = (lw * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
                    let buf = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: row as u64 * lh as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
                    enc.copy_texture_to_buffer(
                        wgpu::TexelCopyTextureInfo { texture: tex, mip_level: m as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                        wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(lh) } },
                        wgpu::Extent3d { width: lw, height: lh, depth_or_array_layers: 1 },
                    );
                    bufs.push((buf, row, lw));
                }
                ctx.queue.submit([enc.finish()]);
                bufs.iter()
                    .map(|(b, row, lw)| crate::read_mapped(&ctx, b).unwrap().chunks(*row as usize).flat_map(|r| r[..(*lw * 4) as usize].to_vec()).collect())
                    .collect()
            };
            let one = levels_of(false);
            let chained = levels_of(true);
            assert_eq!(one.len(), chained.len());
            assert!(one[0].iter().any(|&b| b != 0), "{w}x{h}: level 0 holds the depth");
            for (m, (a, b)) in one.iter().zip(&chained).enumerate() {
                assert!(a == b, "{w}x{h}: level {m} differs in {} of {} bytes", a.iter().zip(b).filter(|(x, y)| x != y).count(), a.len());
            }
            println!("{w}x{h}: {} levels byte-equal", one.len());
        }
    }

    #[test]
    fn hzb_shader_validates_both_paths_in_wgsl_and_msl() {
        validate_wgsl_msl("occlusion_hzb-single", &hzb_source(false));
        validate_wgsl_msl("occlusion_hzb-msaa", &hzb_source(true));
    }
}
