//! (`--car-contact`) The cars' occlusion of the street round them
//! (agents_contact.wgsl): one pass after the city pass, before the water and
//! the occlusion pass, that multiplies the HDR target under and round each
//! car near the eye by the share of the light there the car's body takes
//! away (the form factor of its occluder boxes, eo-agents
//! `vehicles::contact_shape`). Made only with the switch on: without it the
//! agents' module, pipelines and frame are as before.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// (`--people-depth-contact`) frames the people's depth contact was drawn, and
/// frames it was not because the depth or the target could not be read (the
/// fallback: no contact at all, since the city pass's quad is off with it).
static PEOPLE_DEPTH_DRAWN: AtomicU64 = AtomicU64::new(0);
static PEOPLE_DEPTH_UNREAD: AtomicU64 = AtomicU64::new(0);

/// (`--people-depth-contact`) (frames drawn, frames skipped for an unreadable depth or target).
pub fn people_depth_frames() -> (u64, u64) {
    (PEOPLE_DEPTH_DRAWN.load(Ordering::Relaxed), PEOPLE_DEPTH_UNREAD.load(Ordering::Relaxed))
}

/// The pass's pipeline (in the agents' draw module and layout, with the
/// depth as group 3) and the depth's bind group, kept while the depth
/// texture is the same.
pub(crate) struct Contact {
    /// (`--car-contact`) the cars' boxes; None without it.
    pipeline: Option<wgpu::RenderPipeline>,
    /// (`--people-depth-contact`) the people's boxes round the feet
    /// (people_contact_depth.wgsl); None without it.
    people: Option<wgpu::RenderPipeline>,
    bgl: wgpu::BindGroupLayout,
    bind: Mutex<Option<(wgpu::Texture, wgpu::BindGroup)>>,
}

impl Contact {
    /// `module`: the agents' draw module with agents_contact.wgsl appended;
    /// `groups`: its groups 0..2 (the agents' draw group, the look's, the agent data);
    /// `cars`, `people`: which of the two pipelines to make (the module holds their entry points).
    pub(crate) fn new(device: &wgpu::Device, module: &wgpu::ShaderModule, groups: [&wgpu::BindGroupLayout; 3], cars: bool, people: bool) -> Self {
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("agent-contact-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("agent-contact-layout"),
            bind_group_layouts: &[Some(groups[0]), Some(groups[1]), Some(groups[2]), Some(&bgl)],
            immediate_size: 0,
        });
        // dst x src: the colour multiplied by what the car leaves, alpha kept.
        let multiply = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::Src, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
        };
        let make = |label: &str, vs: &str, fs: &str| device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module, entry_point: Some(vs), compilation_options: Default::default(), buffers: &[] },
            // the box's back faces: every pixel whose ray crosses the box, once, the eye inside it or not.
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: Some(wgpu::Face::Front), ..Default::default() },
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some(fs),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend: Some(multiply), write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let pipeline = cars.then(|| make("agent-contact", "ag_contact_vs", "ag_contact_fs"));
        let people = people.then(|| make("people-depth-contact", "people_depth_contact_vs", "people_depth_contact_fs"));
        Self { pipeline, people, bgl, bind: Mutex::new(None) }
    }

    /// Whether the pass can read this depth (single-sample, sampleable).
    pub(crate) fn reads(depth: &wgpu::TextureView) -> bool {
        let t = depth.texture();
        t.sample_count() == 1 && t.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
    }

    /// The pass over `hdr` (single-sample) with `count` agents, on `depth`;
    /// `draw_bg` and `data_bg` the agents' groups 0 and 2 (the look binds 1).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(&self, device: &wgpu::Device, enc: &mut wgpu::CommandEncoder, draw_bg: &wgpu::BindGroup, data_bg: &wgpu::BindGroup, look: &crate::look::LookGpu, hdr: &wgpu::TextureView, depth: &wgpu::TextureView, count: u32) {
        let ht = hdr.texture();
        self.encode_active(device, enc, draw_bg, data_bg, look, hdr, depth, count, (ht.width(), ht.height()));
    }

    /// DRS-aware variant restricting rasterization to `(0..active_size.0, 0..active_size.1)` inside `hdr`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_active(&self, device: &wgpu::Device, enc: &mut wgpu::CommandEncoder, draw_bg: &wgpu::BindGroup, data_bg: &wgpu::BindGroup, look: &crate::look::LookGpu, hdr: &wgpu::TextureView, depth: &wgpu::TextureView, count: u32, active_size: (u32, u32)) {
        if count == 0 {
            return;
        }
        if !Self::reads(depth) || hdr.texture().sample_count() != 1 {
            if self.people.is_some() {
                PEOPLE_DEPTH_UNREAD.fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        if self.people.is_some() {
            PEOPLE_DEPTH_DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        let dt = depth.texture();
        let mut bind = self.bind.lock().unwrap();
        if bind.as_ref().is_none_or(|(t, _)| t != dt) {
            crate::hitch::mark(crate::hitch::Mark::BindGroupCreated, 1);
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("agent-contact-bg"),
                layout: &self.bgl,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(depth) }],
            });
            *bind = Some((dt.clone(), bg));
        }
        let ht = hdr.texture();
        let (hw, hh) = (ht.width().max(1), ht.height().max(1));
        let aw = active_size.0.clamp(1, hw);
        let ah = active_size.1.clamp(1, hh);
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(crate::small_tiles::label("agents-contact")),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: hdr, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if (aw, ah) != (hw, hh) {
            pass.set_viewport(0.0, 0.0, aw as f32, ah as f32, 0.0, 1.0);
            pass.set_scissor_rect(0, 0, aw, ah);
        }
        pass.set_bind_group(0, draw_bg, &[]);
        look.bind_main(&mut pass);
        pass.set_bind_group(2, data_bg, &[]);
        pass.set_bind_group(3, &bind.as_ref().unwrap().1, &[]);
        // each pipeline 36 corners an agent: its box's 12 triangles (the other class draws nothing)
        for p in [&self.pipeline, &self.people].into_iter().flatten() {
            pass.set_pipeline(p);
            pass.draw(0..36, 0..count);
        }
    }
}
