//! Camera visibility for admitted opaque static groups. The index, object,
//! vertex, and material allocations are the same ones the ordinary renderer
//! uses. Only a diagnostics consumer requests a second set of attachments.
use crate::{
    GpuContext, RendererInit,
    cluster_geometry::{
        Cluster,
        nanite_pages::{materials, visibility},
    },
    scene::ObjectKind,
};
use std::sync::{Arc, Mutex, OnceLock};

pub(crate) mod ownership;
mod streamed;
use streamed::Streamed;
pub(super) mod shading;
mod hybrid_camera;
mod cutout;
mod uv0;
#[cfg(test)]
mod hybrid;
#[cfg(test)]
mod shading_tests;
#[cfg(test)]
mod tests;
use wgpu::{Buffer, BufferUsages as Usage, util::DeviceExt};

pub(crate) const ATOMIC64: wgpu::Features =
    wgpu::Features::SHADER_INT64.union(wgpu::Features::SHADER_INT64_ATOMIC_MIN_MAX);

/// Last visibility output. GPU handles are reused on the next frame of
/// the same size. Copy before encoding again to retain an immutable frame.
#[derive(Clone)]
pub struct VisibilityView {
    pub width: u32,
    pub height: u32,
    pub ids: wgpu::Texture,
    pub depth: wgpu::Texture,
    pub pixels: Buffer,
    /// Scene object, registered material, cluster, first triangle in this slot.
    pub slots: Arc<[[u32; 4]]>,
    pub commands: Buffer,
    pub command_offset: u64,
    pub atomic64: bool,
}

impl VisibilityView {
    /// Decode a hardware hit. A zero depth alone does not indicate a miss.
    pub fn decode(&self, pixel: [u32; 2]) -> Option<([u32; 4], u32, f32)> {
        let (id, primitive, depth) = visibility::unpack(pixel)?;
        if primitive >= 128 || !depth.is_finite() || !(0.0..=1.0).contains(&depth) {
            return None;
        }
        Some((*self.slots.get(id as usize)?, primitive, depth))
    }
}

struct Frame {
    view: VisibilityView,
    depth: wgpu::TextureView,
    ids: wgpu::TextureView,
    raster: wgpu::BindGroup,
    resolve: wgpu::BindGroup,
    hybrid: OnceLock<Option<hybrid_camera::Hybrid>>,
}

struct Pipelines {
    layout: wgpu::BindGroupLayout,
    passes: Vec<wgpu::RenderPipeline>,
    resolve: wgpu::RenderPipeline,
    stabilized: Option<bool>,
    uv0: bool,
}

pub(crate) struct Raster {
    pub(super) commands: Buffer,
    first: u64,
    records: Buffer,
    material_words: Buffer,
    slots: Arc<[[u32; 4]]>,
    streamed: Option<Streamed>,
    atomic64: bool,
    gpu: OnceLock<Pipelines>,
    frame: Mutex<Option<Frame>>,
}

/// The cooker keeps a single material per object. Pack both possible cuts
/// independently so a streamed replacement never inherits its parent's
/// triangle count. Palette bases address groups of up to 64 full-width IDs.
fn material_table(slots: &[[u32; 4]], counts: impl Fn(u32) -> [u32; 2]) -> Option<Vec<u32>> {
    let mut palette: Vec<u32> = slots.iter().map(|s| s[1]).collect();
    palette.sort_unstable();
    palette.dedup();
    if palette.last() == Some(&u32::MAX) {
        return None;
    }
    let offset = u32::try_from(slots.len().checked_mul(4)?).ok()?;
    let mut words = Vec::with_capacity(offset as usize + palette.len());
    for &[_, id, cluster, start] in slots {
        let position = u32::try_from(palette.binary_search(&id).ok()?).ok()?;
        let [coarse, fine] = counts(cluster).map(|n| n.saturating_sub(start).min(128));
        if coarse == 0 && fine == 0 {
            return None;
        }
        let encode = |n| materials::single(position % 64, n).unwrap_or(u32::MAX);
        words.extend([
            offset.checked_add(position & !63)?,
            encode(coarse),
            encode(fine),
            fine,
        ]);
    }
    words.extend(palette);
    Some(words)
}

fn material_source() -> String {
    format!(
        "{}\n{}",
        crate::wgsl!("../cluster_geometry/nanite_pages/materials.wgsl"),
        crate::wgsl!("raster/material.wgsl"),
    )
}

fn material(init: &RendererInit<'_>, object_id: u32, allow_cutout: bool) -> Option<u32> {
    let o = init.objects.get(object_id as usize)?;
    let kind = o.object_kind();
    if o.kind != kind
        || o.copy != 0
        || ![
            ObjectKind::Building as u32,
            ObjectKind::Model as u32,
            ObjectKind::Landmark as u32,
            ObjectKind::Kit as u32,
        ]
        .contains(&kind)
    {
        return None;
    }
    let mut id = o.material;
    if kind == ObjectKind::Kit as u32 {
        if crate::kit::is_glass_part(o) {
            return None;
        }
        let first = o.first_index as usize;
        let range = init
            .indices
            .get(first..first.checked_add(o.index_count as usize)?)?;
        let offset = |i: u32| {
            Some(
                init.vertices
                    .get(i.checked_add_signed(o.base_vertex)? as usize)?
                    .color
                    >> 24,
            )
        };
        let first = offset(*range.first()?)?;
        if range.iter().any(|&i| offset(i) != Some(first)) {
            return None;
        }
        id = id.checked_add(first)?;
    }
    if allow_cutout && crate::cluster_geometry::submission::camera_cutout(o, init.materials)
        && (init.materials[id as usize].layer as u32) < init.kit_layers
        && crate::cluster_geometry::submission::exact_cutout_source(o, init.vertices, init.indices)
    {
        return Some(id);
    }
    crate::cluster_geometry::submission::opaque_material(init.materials, id as usize)
        .ok()?
        .then_some(id)
}

impl Raster {
    pub(super) fn new(
        ctx: &GpuContext,
        init: &RendererInit<'_>,
        clusters: &[Cluster],
        cluster_capacity: usize,
        camera: bool,
    ) -> Option<Self> {
        let d = &ctx.device;
        let limits = d.limits();
        if init.sample_count != 1
            || init.multiplier > 1
            || limits.max_storage_buffers_per_shader_stage < 11
            || !d.features().contains(wgpu::Features::PRIMITIVE_INDEX)
            || !ctx
                .adapter
                .get_downlevel_capabilities()
                .flags
                .contains(wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE)
        {
            return None;
        }
        let mut slots = Vec::new();
        let mut table = Vec::<u32>::with_capacity(clusters.len());
        let mut materials = std::collections::BTreeMap::new();
        let allow_cutout = camera && crate::look::shader_features().park_aaa;
        for (id, c) in clusters.iter().enumerate() {
            let m = materials
                .entry(c.object_id)
                .or_insert_with(|| material(init, c.object_id, allow_cutout));
            let Some(m) = *m else {
                table.push(u32::MAX);
                continue;
            };
            table.push(u32::try_from(slots.len()).ok()?);
            // A group fine range belongs to its children. The parent can
            // only select its own coarse triangles.
            let max = if c.children == 0 {
                c.coarse_count.max(c.fine_count)
            } else {
                c.coarse_count
            };
            let count = max.div_ceil(384);
            if slots.len() + count as usize > visibility::MAX_VISIBLE_INDEX as usize + 1 {
                return None;
            }
            for block in 0..count {
                slots.push([c.object_id, m, id as u32, block * 128]);
            }
        }
        // The mapping prefix covers the full bank address space, even
        // when a bank has not been assigned or the view is diagnostic-only.
        table.resize(cluster_capacity, u32::MAX);
        let extra = if camera { streamed::MAX_SLOTS } else { 0 };
        let capacity = slots.len() + extra;
        let bytes = (table.len() + capacity * 5) as u64 * 4;
        if capacity == 0
            || capacity > visibility::MAX_VISIBLE_INDEX as usize + 1
            || bytes
                > limits
                    .max_storage_buffer_binding_size
                    .min(limits.max_buffer_size)
        {
            return None;
        }
        let mut words = material_table(&slots, |id| {
            let c = &clusters[id as usize];
            [
                c.coarse_count / 3,
                if c.children == 0 { c.fine_count / 3 } else { 0 },
            ]
        })?;
        crate::cluster_geometry::submission::displacement::tag_patch_materials(&slots, clusters, &mut words)?;
        // Reserve all headers before the existing palette. Dynamic
        // stream slots append their own full-width material IDs.
        let palette = slots.len() * 4;
        if camera {
            for header in words[..palette].chunks_exact_mut(4) {
                header[0] += (extra * 4) as u32;
            }
            let ids = words.split_off(palette);
            words.resize(capacity * 4, 0);
            words.extend(ids);
        }
        let streamed = camera.then(|| Streamed::new(&slots, &words, init));
        words.resize(words.len() + extra, 0);
        let material_words = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Nanite material ranges and palette"),
            contents: bytemuck::cast_slice(&words),
            usage: Usage::STORAGE | Usage::COPY_DST,
        });
        let first = table.len() as u64 * 4;
        table.resize(bytes as usize / 4, 0);
        let commands = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Nanite visible slot draw commands"),
            contents: bytemuck::cast_slice(&table),
            usage: Usage::STORAGE | Usage::INDIRECT | Usage::COPY_DST | Usage::COPY_SRC,
        });
        let records = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nanite visible slot owners"),
            size: capacity as u64 * 16,
            usage: Usage::VERTEX | Usage::STORAGE | Usage::COPY_DST,
            mapped_at_creation: false,
        });
        if !slots.is_empty() {
            // The CPU slot table retains its original triangle offsets.
            // Only the GPU raster records carry the hardware-only marker.
            if allow_cutout {
                let mut cutouts = 0;
                for s in &mut slots {
                    if init.materials[s[1] as usize].uses_uv0_cutout() {
                        s[3] |= cutout::HARDWARE_ONLY;
                        cutouts += 1;
                    }
                }
                eprintln!("Nanite camera: {cutouts} rigid UV0 cutout slots registered for hardware visibility");
            }
            ctx.queue.write_buffer(&records, 0, bytemuck::cast_slice(&slots));
            if allow_cutout {
                for s in &mut slots { s[3] &= !cutout::HARDWARE_ONLY; }
            }
        }
        Some(Self {
            commands,
            first,
            records,
            material_words,
            slots: slots.into(),
            streamed,
            atomic64: d.features().contains(ATOMIC64),
            gpu: OnceLock::new(),
            frame: Mutex::new(None),
        })
    }

    pub(super) fn bytes(&self) -> u64 {
        self.commands.size() + self.records.size() + self.material_words.size()
    }

    pub(super) fn clear(&self, enc: &mut wgpu::CommandEncoder) {
        enc.clear_buffer(&self.commands, self.first, None);
    }

    pub(super) fn view(&self) -> Option<VisibilityView> {
        self.frame.lock().unwrap().as_ref().map(|f| f.view.clone())
    }

    pub(crate) fn install(
        &self,
        d: &wgpu::Device,
        draw: &wgpu::BindGroupLayout,
        lighting: &wgpu::BindGroupLayout,
        src: &str,
        attrs: &[wgpu::VertexAttribute],
    ) {
        self.install_shaders(d, draw, lighting, src, attrs, &raster_source(self.atomic64));
    }

    fn install_shaders(
        &self,
        d: &wgpu::Device,
        draw: &wgpu::BindGroupLayout,
        lighting: &wgpu::BindGroupLayout,
        src: &str,
        attrs: &[wgpu::VertexAttribute],
        fragment_src: &str,
    ) {
        let vertex_src = vertex_source(src);
        let resolve_src = resolve_source();
        let shader = |label, text: &str| {
            d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(text.into()),
            })
        };
        // A direct-UV specialization must never bypass the existing
        // fail-closed mask guard on a streamed camera.
        let mask_required = self.streamed.is_some() && crate::look::shader_features().park_aaa;
        let uv = (d.limits().max_storage_buffers_per_shader_stage >= 12
            && (!mask_required || vertex_src.contains("let park_aaa_discard = alb.a < m.base.a;")))
            .then(|| uv0::visibility(&vertex_src, fragment_src)).flatten();
        let uv0 = uv.is_some();
        let (vertex, fragment) = if let Some(text) = uv.or_else(|| cutout::source(&vertex_src, fragment_src)) {
            let shader = shader("Nanite city projection and cutout visibility", &text);
            (shader.clone(), shader)
        } else {
            if mask_required {
                // A missing cutout specialization must never turn a hole
                // into an opaque occluder. Leave the assembled draws intact.
                eprintln!("Nanite visibility unavailable: missing UV0 cutout specialization");
                return;
            }
            (shader("Nanite city projection", &vertex_src), shader("Nanite opaque visibility", fragment_src))
        };
        let resolve = shader("Nanite material ID export", &resolve_src);
        let binding = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let entries = [
            binding(0, wgpu::BufferBindingType::Storage { read_only: false }),
            binding(1, wgpu::BufferBindingType::Uniform),
            binding(2, wgpu::BufferBindingType::Storage { read_only: false }),
        ];
        let group = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Nanite visibility target"),
            entries: &entries[..if uv0 { 3 } else { 2 }],
        });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Nanite hardware raster"),
            bind_group_layouts: &[Some(draw), Some(lighting), Some(&group)],
            immediate_size: 0,
        });
        let pipeline = |entry: &str, export: bool| {
            let buffers = [
                Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<crate::scene::Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: attrs,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: 16,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &[wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Uint32,
                        offset: 0,
                        shader_location: 3,
                    }],
                }),
            ];
            let output = [Some(wgpu::ColorTargetState {
                format: crate::IDS_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })];
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: (!export).then_some(&layout),
                vertex: wgpu::VertexState {
                    module: if export { &resolve } else { &vertex },
                    entry_point: Some(if export { "resolve_vs" } else { "vs" }),
                    compilation_options: Default::default(),
                    buffers: if export { &[] } else { &buffers },
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: crate::DEPTH_FORMAT,
                    depth_write_enabled: Some(export),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: if export { &resolve } else { &fragment },
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: if export { &output } else { &[] },
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let passes = if self.atomic64 {
            vec![pipeline("write_visibility", false)]
        } else {
            vec![pipeline("write_z", false), pipeline("write_id", false)]
        };
        let export = pipeline("resolve_ids", true);
        assert!(
            self.gpu
                .set(Pipelines {
                    layout: group,
                    uv0,
                    passes,
                    resolve: export,
                    stabilized: [true, false].into_iter().find(|on| {
                        src.contains(&format!("const SF_Z_STABILIZE: bool = {on};"))
                    }),
                })
                .is_ok()
        );
    }

    fn create_frame(
        &self,
        d: &wgpu::Device,
        gpu: &Pipelines,
        width: u32,
        height: u32,
    ) -> Option<Frame> {
        // Reference replays must never publish inputs to a live owner.
        self.frame_with_maps(d, gpu, width, height, None)
    }

    fn frame_with_maps(
        &self,
        d: &wgpu::Device,
        gpu: &Pipelines,
        width: u32,
        height: u32,
        owner: Option<&ownership::Ownership>,
    ) -> Option<Frame> {
        let owner = owner.filter(|o| gpu.uv0 && o.uv_start != 0);
        let count = u64::from(width) * u64::from(height);
        let size = count.checked_mul(8)?;
        let limits = d.limits();
        if size == 0
            || size
                > limits
                    .max_buffer_size
                    .min(limits.max_storage_buffer_binding_size)
        {
            return None;
        }
        let pixels = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Nanite visibility buffer"),
            size,
            usage: Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC,
            mapped_at_creation: false,
        });
        let dimensions = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Nanite visibility extent"),
            contents: bytemuck::cast_slice(&[width, height, (self.first / 4) as u32, owner.map_or(0, |o| o.uv_start)]),
            usage: Usage::UNIFORM,
        });
        let texture = |label, format| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let ids = texture("Nanite scene and material IDs", crate::IDS_FORMAT);
        let depth = texture("Nanite camera depth", crate::DEPTH_FORMAT);
        let bind = |label, layout: &wgpu::BindGroupLayout, buffers: &[&Buffer]| {
            let entries = buffers
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect::<Vec<_>>();
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries,
            })
        };
        let disabled = (gpu.uv0 && owner.is_none()).then(|| d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("No Nanite material inputs"),
            size: 4,
            usage: Usage::STORAGE,
            mapped_at_creation: false,
        }));
        let mut targets = vec![&pixels, &dimensions];
        if let Some(data) = owner.map(|o| &o.data).or(disabled.as_ref()) {
            targets.push(data);
        }
        Some(Frame {
            hybrid: OnceLock::new(),
            depth: depth.create_view(&Default::default()),
            ids: ids.create_view(&Default::default()),
            raster: bind(
                "Nanite hardware writes",
                &gpu.layout,
                &targets,
            ),
            resolve: bind(
                "Nanite depth and identity",
                &gpu.resolve.get_bind_group_layout(0),
                &[
                    &pixels,
                    &dimensions,
                    &self.records,
                    &self.commands,
                    &self.material_words,
                ],
            ),
            view: VisibilityView {
                width,
                height,
                pixels,
                ids,
                depth,
                slots: self.slots.clone(),
                commands: self.commands.clone(),
                command_offset: self.first,
                atomic64: self.atomic64,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &self,
        d: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        draw: &wgpu::BindGroup,
        renderer: &crate::Renderer,
        feedback: Option<(&Buffer, u32)>,
        size: (u32, u32),
    ) {
        let source = feedback.and_then(|(feedback, counter)| {
            self.streamed.as_ref()?;
            Some(hybrid_camera::Inputs {
                frame: &renderer.frame_buf, look: renderer.look.look_buffer(),
                objects: &renderer.object_buf, feedback, counter,
                stabilized: self.gpu.get()?.stabilized?,
            })
        });
        let owner = renderer.cluster_draw.as_ref().and_then(|c| c.shading.as_ref()).map(|s| &s.ownership);
        self.encode_camera(
            d, enc, draw, |pass| renderer.look.bind_main(pass),
            &renderer.vertex_buf, &renderer.index_buf, size, source, owner,
        );
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_with(
        &self,
        d: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        draw: &wgpu::BindGroup,
        bind_light: impl Fn(&mut wgpu::RenderPass<'_>),
        vb: &Buffer,
        ib: &Buffer,
        size: (u32, u32),
    ) {
        self.encode_visibility(d, enc, draw, bind_light, vb, ib, size, None);
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn encode_visibility(
        &self,
        d: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        draw: &wgpu::BindGroup,
        bind_light: impl Fn(&mut wgpu::RenderPass<'_>),
        vb: &Buffer,
        ib: &Buffer,
        size: (u32, u32),
        source: Option<hybrid_camera::Inputs<'_>>,
    ) {
        self.encode_camera(d, enc, draw, bind_light, vb, ib, size, source, None);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_camera(
        &self,
        d: &wgpu::Device,
        enc: &mut wgpu::CommandEncoder,
        draw: &wgpu::BindGroup,
        bind_light: impl Fn(&mut wgpu::RenderPass<'_>),
        vb: &Buffer,
        ib: &Buffer,
        size: (u32, u32),
        source: Option<hybrid_camera::Inputs<'_>>,
        owner: Option<&ownership::Ownership>,
    ) {
        let Some(gpu) = self.gpu.get() else { return };
        let mut frame = self.frame.lock().unwrap();
        if frame
            .as_ref()
            .is_none_or(|f| (f.view.width, f.view.height) != size)
        {
            *frame = self.frame_with_maps(d, gpu, size.0, size.1, owner);
        }
        let Some(f) = frame.as_mut() else { return };
        if let Some(streamed) = &self.streamed {
            f.view.slots = streamed.slots.lock().unwrap().clone();
        }
        enc.clear_buffer(&f.view.pixels, 0, None);
        let depth = |store| wgpu::RenderPassDepthStencilAttachment {
            view: &f.depth,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0.),
                store,
            }),
            stencil_ops: None,
        };
        let hybrid = source.and_then(|input| {
            f.hybrid.get_or_init(|| hybrid_camera::Hybrid::new(d, self, &f.view, vb, ib, input)).as_ref()
        });
        for (index, pipeline) in gpu.passes.iter().enumerate() {
            let (commands, first) = if let Some(h) = hybrid {
                h.encode(enc, index, f.view.slots.len() as u32);
                (&h.indirect, 0)
            } else {
                (&self.commands, self.first)
            };
            // The depth attachment defines the viewport. All fragments
            // participate, including equal depth. No color writes here.
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(crate::small_tiles::label("Nanite hardware visibility")),
                depth_stencil_attachment: Some(depth(wgpu::StoreOp::Discard)),
                timestamp_writes: crate::pass_stamps::stamp("Nanite hardware visibility").render(),
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, draw, &[]);
            bind_light(&mut pass);
            pass.set_bind_group(2, &f.raster, &[]);
            pass.set_vertex_buffer(0, vb.slice(..));
            pass.set_vertex_buffer(1, self.records.slice(..));
            pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.multi_draw_indexed_indirect(commands, first, f.view.slots.len() as u32);
        }
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Nanite scene ID and depth export"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &f.ids,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: u32::MAX as f64,
                        g: u32::MAX as f64,
                        b: 0.,
                        a: 0.,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(depth(wgpu::StoreOp::Store)),
            timestamp_writes: crate::pass_stamps::stamp("Nanite scene ID and depth export").render(),
            ..Default::default()
        });
        pass.set_pipeline(&gpu.resolve);
        pass.set_bind_group(0, &f.resolve, &[]);
        pass.draw(0..3, 0..1);
    }
}

// Use the exact city projection, including jitter and depth stabilization.
// First instance now indexes a visible slot. Its second vertex stream
// carries the original object index for all position and material reads.
fn vertex_source(src: &str) -> String {
    let arg = "@builtin(instance_index) inst: u32,";
    let object = "let o = objects[inst];";
    let start = src.find("@vertex\nfn vs(").expect("city vertex entry");
    let (head, vs) = src.split_at(start);
    assert!(vs.contains(arg) && vs.contains(object) && vs.contains("out.object = inst;"));
    let vs = vs
        .replacen(
            arg,
            "@location(3) scene_object: u32, @builtin(instance_index) inst: u32,",
            1,
        )
        .replacen(object, "let o = objects[scene_object];", 1);
    format!("{head}{vs}")
}

fn raster_source(atomic64: bool) -> String {
    let common = crate::wgsl!("../cluster_geometry/nanite_pages/visibility.wgsl");
    let raw = crate::wgsl!("../cluster_geometry/nanite_pages/hardware.wgsl");
    let (types, passes) = raw.split_once("// BEGIN BUFFER64").unwrap();
    let (wide, pair) = passes.split_once("// END BUFFER64").unwrap();
    let path = if atomic64 { wide } else { pair };
    format!("enable primitive_index;\n{common}\n{types}\n{path}")
}

fn resolve_source() -> String {
    format!(
        "{}\n{}\n{}",
        crate::wgsl!("../cluster_geometry/nanite_pages/visibility.wgsl"),
        material_source(),
        crate::wgsl!("../cluster_geometry/nanite_pages/resolve.wgsl")
    )
}
