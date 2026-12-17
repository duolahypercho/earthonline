//! (`--tree-impostors`, off by default here; on in eo-app's play look) The
//! distant trees as octahedral impostors (impostor_bake.rs bakes them,
//! tree_impostors.wgsl draws them): a far tree tagged `hlod_trees::SPECIES_IMPOSTOR`
//! (its form's layer in its `species`, its yaw, scale and tint jitter in its
//! `seed`: `hlod_trees::FarTree::impostor`) is drawn from the far trees' own
//! buffer, block cull and draws by this pipeline, not as a card. The street trees
//! hand over from the props where their mid level ends (props_lib2.rs
//! `TREE_MID_END_M`): the props fade out there (props_cull.wgsl `ti:`) as the
//! impostor fades in over the same band. The park trees take the far cards'
//! place and range.
//!
//! The two layers are BC7 texture arrays, one layer a form (`impostor_bake`
//! `SIDE`, `AUX_SIDE`), written a level of a layer a frame (`pump`, at most
//! `hlod_trees::WRITE_BYTES_PER_FRAME`); the trees draw as impostors once all
//! of them are written. Without BC7 (`TEXTURE_COMPRESSION_BC`) the switch does
//! nothing: the cards draw as before.

use crate::impostor_bake::{self, ImpostorInfo, ImpostorSet, Layout};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

pub const WGSL: crate::shader_src::WgslSrc = crate::shader_src::WgslSrc(|| crate::wgsl!("tree_impostors.wgsl"));
/// What the draw and the far shadow casters share.
pub const COMMON_WGSL: crate::shader_src::WgslSrc = crate::shader_src::WgslSrc(|| crate::wgsl!("tree_impostors_common.wgsl"));
/// The far shadow map's casters (far_shadow.rs).
pub const SHADOW_WGSL: crate::shader_src::WgslSrc = crate::shader_src::WgslSrc(|| crate::wgsl!("tree_impostors_shadow.wgsl"));
/// The albedo level the shadow casters read (a far map texel is about two view texels).
const SHADOW_LOD: f32 = 1.0;

static REQUESTED: AtomicBool = AtomicBool::new(false);
static SUPPORTED: AtomicBool = AtomicBool::new(false);
static SHADOWS: AtomicBool = AtomicBool::new(true);

/// (`--no-tree-impostor-shadow` turns it off) The impostors cast into the far sun map.
pub fn set_shadows(on: bool) {
    SHADOWS.store(on, Ordering::Relaxed);
}

pub fn shadows() -> bool {
    SHADOWS.load(Ordering::Relaxed)
}

/// Set with the command line, before the world loads (eo-app, from `--tree-impostors`).
pub fn set_enabled(on: bool) {
    REQUESTED.store(on, Ordering::Relaxed);
}

/// Set by `GpuContext::new`: the adapter samples BC7.
pub fn set_supported(on: bool) {
    SUPPORTED.store(on, Ordering::Relaxed);
}

/// Asked for (the far list tags its trees then, harmless to the cards).
pub fn requested() -> bool {
    REQUESTED.load(Ordering::Relaxed)
}

/// Asked for and drawable: the props' street trees leave the camera at their mid level's end
/// only then (props_lib2.rs `LibExtras::tree_impostors`).
pub fn enabled() -> bool {
    requested() && SUPPORTED.load(Ordering::Relaxed)
}

/// The street trees' hand-over band (m, the props' distance to the bounding sphere): their
/// props' fade-out before their camera end (props_cull.wgsl `pr_fade`, `PR_FADE_BAND`).
pub fn street_band() -> [f32; 2] {
    let end = crate::props_lib2::TREE_MID_END_M;
    [end * (1.0 - crate::props_lib2::FADE_BAND), end]
}

/// The leaves' and the bark's roughness (a leaf seen whole from far: the props' leaf
/// material's 0.7 dulled, an arbor leaf's cuticle widened by its many leaves a pixel).
const LEAF_ROUGH: f32 = 0.8;
const ARBOR_ROUGH: f32 = 0.6;
const BARK_ROUGH: f32 = 0.92;

/// The draw module: the far layer's city shader (its light), the bake's and the tags'
/// constants, tree_impostors.wgsl, the path's index (as `hlod_trees::draw_shader_source`).
pub fn shader_source(fallback: bool, late_discard: bool) -> String {
    let box_detail = crate::wgsl!("box_detail.wgsl");
    let index = if fallback {
        "@group(2) @binding(5) var<storage, read> ft_list: array<u32>;\nfn ft_index(ii: u32) -> u32 { return ft_list[ii]; }\n"
    } else {
        "fn ft_index(ii: u32) -> u32 { return ii; }\n"
    };
    crate::look::sf_select(&format!(
        "{}\n{}const TI_LEVELS: u32 = {}u;\nconst TI_FLAG_ARBOR: u32 = {}u;\nconst TI_FLAG_DETAIL: u32 = {}u;\nconst TI_FLAG_LEAF_MOMENT: u32 = {}u;\nconst TI_DETAIL_SCALE: u32 = {}u;\nconst TI_PAGE_SHIFT: u32 = {}u;\nconst TI_BARK_CODE: f32 = {:?};\nconst TI_LEAF_ROUGH: f32 = {:?};\nconst TI_ARBOR_ROUGH: f32 = {:?};\nconst TI_BARK_ROUGH: f32 = {:?};\n// props_leaf_pbr.wgsl `LP_T_OVER_R`, `LP_FWD_G`, `LP_FWD_SHARE`, `LP_TINT`\nconst TI_T_OVER_R: vec3<f32> = vec3<f32>(0.8, 0.95, 0.35);\nconst TI_FWD_G: f32 = 0.5;\nconst TI_FWD_SHARE: f32 = 0.3;\nconst TI_TINT: f32 = 0.06;\nconst TI_COVER_TEST: f32 = {:?};\nconst TI_LEAF_CHROMA: vec3<f32> = vec3<f32>(0.64, 1.17, 0.50);\n{box_detail}\n{COMMON_WGSL}\n{WGSL}\n{index}const TI_LATE_DISCARD: bool = {late_discard};\n",
        crate::look::city_shader_source_far(),
        shared_consts(),
        impostor_bake::LEVELS,
        impostor_bake::FLAG_ARBOR,
        impostor_bake::FLAG_DETAIL,
        impostor_bake::FLAG_LEAF_MOMENT,
        impostor_bake::DETAIL_SCALE,
        impostor_bake::PAGE_SHIFT,
        impostor_bake::BARK_CODE,
        LEAF_ROUGH,
        ARBOR_ROUGH,
        BARK_ROUGH,
        impostor_bake::COVER_TEST,
    ))
}

/// The grid's and the tags' constants both modules read.
fn shared_consts() -> String {
    format!(
        "const TI_GRID: u32 = {}u;\nconst TI_FRAME: f32 = {:?};\nconst TI_AUX_FRAME: f32 = {:?};\nconst TI_FLAG: u32 = {}u;\nconst TI_INDEX_SHIFT: u32 = {}u;\n",
        impostor_bake::GRID,
        impostor_bake::FRAME as f32,
        impostor_bake::AUX_FRAME as f32,
        crate::hlod_trees::SPECIES_IMPOSTOR,
        crate::hlod_trees::IMPOSTOR_SHIFT
    )
}

/// The far shadow casters' module (its own: no city shader, no fragment output).
pub fn shadow_source() -> String {
    // (`--bounce-color`, `// sf:BOUNCE_COLOR+`) the casters' albedo entry point; without it the file as it was
    format!("{}const TI_SHADOW_LOD: f32 = {SHADOW_LOD:?};\n{COMMON_WGSL}\n{}", shared_consts(), crate::look::sf_select(&SHADOW_WGSL))
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    range: [f32; 4],
    misc: [f32; 4],
}

struct Atlas {
    albedo: wgpu::Texture,
    aux: wgpu::Texture,
    albedo_view: wgpu::TextureView,
    table: wgpu::Buffer,
    bg: wgpu::BindGroup,
    bytes: u64,
}

/// The far shadow casters' pipeline and (once the set and the far map are both there) group.
struct Shadow {
    pipeline: wgpu::RenderPipeline,
    /// (`--bounce-color`) the same casters into ring 1 with its albedo layer (far_shadow.rs `ALBEDO_FORMAT`).
    albedo_pipeline: Option<wgpu::RenderPipeline>,
    bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    bg: OnceLock<wgpu::BindGroup>,
}

/// A level of a layer still to write.
struct Upload {
    aux: bool,
    layer: u32,
    level: u32,
    bytes: Vec<u8>,
}

/// (the resident lab) The impostors' draw and far shadow casters (plain, `--bounce-color` albedo).
pub(crate) struct LabImpostors {
    draw: wgpu::RenderPipeline,
    shadow: wgpu::RenderPipeline,
    albedo: Option<wgpu::RenderPipeline>,
}

impl TreeImpostors {
    /// (the resident lab) The pipelines built again from the shader sources in force.
    pub(crate) fn lab_pipes_build(&self) -> Option<LabImpostors> {
        self.lab.as_ref().map(|b| b())
    }

    /// (the resident lab) Draw with `p` from now on; returns the pipelines drawn with until now.
    pub(crate) fn lab_pipes_swap(&mut self, p: LabImpostors) -> LabImpostors {
        use std::mem::replace as r;
        LabImpostors { draw: r(&mut self.pipeline, p.draw), shadow: r(&mut self.shadow.pipeline, p.shadow), albedo: r(&mut self.shadow.albedo_pipeline, p.albedo) }
    }
}

pub struct TreeImpostors {
    pipeline: wgpu::RenderPipeline,
    /// (the resident lab) the draw's and the casters' builder, kept.
    lab: crate::lab::Builder<LabImpostors>,
    bgl: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    fallback: bool,
    atlas: OnceLock<Atlas>,
    pending: Mutex<std::collections::VecDeque<Upload>>,
    ready: AtomicBool,
    layout: OnceLock<Layout>,
    shadow: Shadow,
    pub bytes: u64,
}

pub struct TreeImpostorsInit<'a> {
    pub device: &'a wgpu::Device,
    pub draw_bgl: &'a wgpu::BindGroupLayout,
    pub main_bgl: &'a wgpu::BindGroupLayout,
    pub sample_count: u32,
    pub debug_ids: bool,
    pub fallback: bool,
    pub late_discard: bool,
}

impl TreeImpostors {
    /// The pipeline (the set comes later: `supply`). None without BC7.
    pub fn new(i: &TreeImpostorsInit) -> Option<Self> {
        let d = i.device;
        if !d.features().contains(wgpu::Features::TEXTURE_COMPRESSION_BC) {
            eprintln!("tree impostors: no BC7 on this adapter; the far trees draw as cards");
            return None;
        }
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let ro = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None };
        let tex = wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false };
        let mut entries = vec![
            wgpu::BindGroupLayoutEntry { binding: 0, visibility: vf, ty: ro, count: None },
            wgpu::BindGroupLayoutEntry { binding: 1, visibility: vf, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, ty: tex, count: None },
            wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::FRAGMENT, ty: tex, count: None },
            wgpu::BindGroupLayoutEntry { binding: 4, visibility: vf, ty: ro, count: None },
        ];
        if i.fallback {
            entries.push(wgpu::BindGroupLayoutEntry { binding: 5, visibility: wgpu::ShaderStages::VERTEX, ty: ro, count: None });
        }
        let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("tree-impostors-bgl"), entries: &entries });
        let params = d.create_buffer(&wgpu::BufferDescriptor { label: Some("tree-impostors-params"), size: std::mem::size_of::<Params>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        // the far shadow casters
        let e = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let vs = wgpu::ShaderStages::VERTEX;
        let fs = wgpu::ShaderStages::FRAGMENT;
        let sbgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tree-impostor-shadow-bgl"),
            entries: &[
                e(0, vs, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: None }),
                e(1, vs, ro),
                e(2, fs, tex),
                e(3, vs, ro),
                e(4, fs, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
            ],
        });
        // (the resident lab keeps this builder to build the draw and the casters again)
        let (pipes, lab) = {
            let (d, draw_bgl, main_bgl, bgl, sbgl) = (d.clone(), i.draw_bgl.clone(), i.main_bgl.clone(), bgl.clone(), sbgl.clone());
            let (fallback, late_discard, sample_count, debug_ids) = (i.fallback, i.late_discard, i.sample_count, i.debug_ids);
            crate::lab::built(move || {
        let d = &d;
        let module = crate::pipeline_threads::module(&d, Some("tree_impostors.wgsl"), &shader_source(fallback, late_discard));
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("tree-impostors-layout"), bind_group_layouts: &[Some(&draw_bgl), Some(&main_bgl), Some(&bgl)], immediate_size: 0 });
        let color = wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL };
        let ids = wgpu::ColorTargetState { format: crate::IDS_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL };
        let targets_ids = [Some(color.clone()), Some(ids)];
        let targets = [Some(color)];
        let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("tree-impostors"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("ti_vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState { format: crate::DEPTH_FORMAT, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Greater), stencil: Default::default(), bias: Default::default() }),
            multisample: wgpu::MultisampleState { count: sample_count, ..Default::default() },
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some(if debug_ids { "ti_fs_ids" } else { "ti_fs" }), compilation_options: Default::default(), targets: if debug_ids { &targets_ids } else { &targets } }),
            multiview_mask: None,
            cache: None,
        });
        let smod = crate::pipeline_threads::module(&d, Some("tree_impostors_shadow.wgsl"), &shadow_source());
        let slay = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("tree-impostor-shadow-layout"), bind_group_layouts: &[Some(&sbgl)], immediate_size: 0 });
        let bias = wgpu::DepthBiasState { constant: 0, slope_scale: crate::far_shadow::CASTER_SLOPE_SCALE, clamp: crate::far_shadow::CASTER_BIAS_CLAMP };
        let spipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("tree-impostor-far-shadow"),
            layout: Some(&slay),
            vertex: wgpu::VertexState { module: &smod, entry_point: Some("ti_shadow_vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState { format: crate::far_shadow::FORMAT, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Less), stencil: Default::default(), bias }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &smod, entry_point: Some("ti_shadow_fs"), compilation_options: Default::default(), targets: &[] }),
            multiview_mask: None,
            cache: None,
        });
        // (`--bounce-color`) ring 1's tiles draw with the albedo layer: the casters' albedo too.
        let albedo_pipeline = crate::far_shadow::albedo_compiled().then(|| {
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("tree-impostor-far-shadow-albedo"),
                layout: Some(&slay),
                vertex: wgpu::VertexState { module: &smod, entry_point: Some("ti_shadow_vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState { format: crate::far_shadow::FORMAT, depth_write_enabled: Some(true), depth_compare: Some(wgpu::CompareFunction::Less), stencil: Default::default(), bias }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &smod,
                    entry_point: Some("ti_shadow_albedo_fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: crate::far_shadow::ALBEDO_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                }),
                multiview_mask: None,
                cache: None,
            })
        });
        LabImpostors { draw: pipeline, shadow: spipe, albedo: albedo_pipeline }
            })
        };
        let LabImpostors { draw: pipeline, shadow: spipe, albedo: albedo_pipeline } = pipes;
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor { label: Some("tree-impostor-shadow-sampler"), mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, mipmap_filter: wgpu::MipmapFilterMode::Linear, ..Default::default() });
        let shadow = Shadow { pipeline: spipe, albedo_pipeline, bgl: sbgl, sampler, bg: OnceLock::new() };
        Some(Self { pipeline, lab, bgl, params, fallback: i.fallback, atlas: OnceLock::new(), pending: Default::default(), ready: AtomicBool::new(false), layout: OnceLock::new(), shadow, bytes: std::mem::size_of::<Params>() as u64 })
    }

    /// The baked set (once; a later one is ignored): its layers' textures and the forms'
    /// table, bound with the far trees' buffer (`trees`) and the list (`list`, the fallback's);
    /// its levels written by `pump`. `fades`: each form's props sphere (`ImpostorInfo::fade`).
    pub fn supply(&self, device: &wgpu::Device, trees: &wgpu::Buffer, list: Option<&wgpu::Buffer>, set: ImpostorSet, fades: &[[f32; 4]]) -> u64 {
        if self.atlas.get().is_some() || set.forms.is_empty() {
            return 0;
        }
        use wgpu::util::DeviceExt;
        let n = set.forms.len() as u32;
        let texture = |label: &str, side: u32, levels: u32, format| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: n },
                mip_level_count: levels,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let albedo = texture("tree-impostor-albedo", impostor_bake::SIDE, impostor_bake::LEVELS, wgpu::TextureFormat::Bc7RgbaUnormSrgb);
        let aux = texture("tree-impostor-aux", impostor_bake::AUX_SIDE, impostor_bake::AUX_LEVELS, wgpu::TextureFormat::Bc7RgbaUnorm);
        let mut info: Vec<ImpostorInfo> = set.forms.iter().map(|f| f.info).collect();
        for (k, i) in info.iter_mut().enumerate() {
            i.fade = fades.get(k).copied().unwrap_or([0.0; 4]);
        }
        let table = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("tree-impostor-forms"), contents: bytemuck::cast_slice(&info), usage: wgpu::BufferUsages::STORAGE });
        let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let (va, vx) = (view(&albedo), view(&aux));
        let mut entries = vec![
            wgpu::BindGroupEntry { binding: 0, resource: trees.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: self.params.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&va) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&vx) },
            wgpu::BindGroupEntry { binding: 4, resource: table.as_entire_binding() },
        ];
        if let (true, Some(l)) = (self.fallback, list) {
            entries.push(wgpu::BindGroupEntry { binding: 5, resource: l.as_entire_binding() });
        }
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("tree-impostors-bg"), layout: &self.bgl, entries: &entries });
        let bytes = set.bytes() + (info.len() * std::mem::size_of::<ImpostorInfo>()) as u64;
        let mut p = self.pending.lock().unwrap();
        for (layer, f) in set.forms.into_iter().enumerate() {
            for (level, b) in f.albedo.into_iter().enumerate() {
                p.push_back(Upload { aux: false, layer: layer as u32, level: level as u32, bytes: b });
            }
            for (level, b) in f.aux.into_iter().enumerate() {
                p.push_back(Upload { aux: true, layer: layer as u32, level: level as u32, bytes: b });
            }
        }
        drop(p);
        let _ = self.layout.set(set.layout);
        let _ = self.atlas.set(Atlas { albedo, aux, albedo_view: va, table, bg, bytes });
        bytes
    }

    /// One frame of the layers' upload (at most `hlod_trees::WRITE_BYTES_PER_FRAME`); the
    /// impostors draw once every level is written. Returns the bytes written.
    pub fn pump(&self, queue: &wgpu::Queue) -> u64 {
        let Some(a) = self.atlas.get() else { return 0 };
        if self.ready.load(Ordering::Relaxed) {
            return 0;
        }
        let mut p = self.pending.lock().unwrap();
        let mut written = 0usize;
        while let Some(u) = p.front() {
            if written > 0 && written + u.bytes.len() > crate::hlod_trees::WRITE_BYTES_PER_FRAME {
                break;
            }
            let u = p.pop_front().unwrap();
            let side = if u.aux { impostor_bake::AUX_SIDE } else { impostor_bake::SIDE } >> u.level;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: if u.aux { &a.aux } else { &a.albedo }, mip_level: u.level, origin: wgpu::Origin3d { x: 0, y: 0, z: u.layer }, aspect: wgpu::TextureAspect::All },
                &u.bytes,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(side / 4 * 16), rows_per_image: Some(side / 4) },
                wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
            );
            written += u.bytes.len();
        }
        if p.is_empty() {
            self.ready.store(true, Ordering::Relaxed);
        }
        written as u64
    }

    /// Every layer written: the tagged trees draw here, not as cards.
    pub fn ready(&self) -> bool {
        self.ready.load(Ordering::Relaxed)
    }

    pub fn layout(&self) -> Option<Layout> {
        self.layout.get().copied()
    }

    /// The layers' bytes once supplied.
    pub fn atlas_bytes(&self) -> u64 {
        self.atlas.get().map_or(0, |a| a.bytes)
    }

    /// The frame's hand-over ranges (`park`: the far cards' near and full, m).
    pub fn update(&self, queue: &wgpu::Queue, on: bool, park: [f32; 2]) {
        let [a, b] = street_band();
        let p = Params { range: [a, b, park[0], park[1]], misc: [(on && self.ready()) as u32 as f32, 0.0, 0.0, 0.0] };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
    }

    /// (far_shadow.rs, in a ring tile's depth pass) The `count` far trees of `trees` as the far
    /// map's casters, the ring's view at `offset` of `views`; nothing until the layers are up.
    /// `albedo`: (`--bounce-color`) the pass writes ring 1's albedo layer too.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_far_shadow(&self, device: &wgpu::Device, pass: &mut wgpu::RenderPass<'_>, views: &wgpu::Buffer, view_size: u64, offset: u32, trees: &wgpu::Buffer, count: u32, albedo: bool) {
        let Some(a) = self.atlas.get().filter(|_| self.ready() && count > 0 && shadows()) else { return };
        let pipeline = if albedo { self.shadow.albedo_pipeline.as_ref() } else { Some(&self.shadow.pipeline) };
        let Some(pipeline) = pipeline else { return };
        let bg = self.shadow.bg.get_or_init(|| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tree-impostor-shadow-bg"),
                layout: &self.shadow.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: views, offset: 0, size: std::num::NonZeroU64::new(view_size) }) },
                    wgpu::BindGroupEntry { binding: 1, resource: trees.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&a.albedo_view) },
                    wgpu::BindGroupEntry { binding: 3, resource: a.table.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.shadow.sampler) },
                ],
            })
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bg, &[offset]);
        pass.draw(0..6, 0..count);
    }

    /// With the far trees' draws: this pipeline and its group, then `draws` issues them.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, draws: impl FnOnce(&mut wgpu::RenderPass<'_>)) {
        let Some(a) = self.atlas.get().filter(|_| self.ready()) else { return };
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(2, &a.bg, &[]);
        draws(pass);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both paths' modules parse and validate (naga, on the CPU), with and without the
    /// temporal fade's text.
    #[test]
    fn the_impostor_shader_validates_on_both_paths() {
        use crate::look::{AAA_DETAIL, NATURE_CROWN, NATURE_FOLIAGE, NATURE_LOD_FADE, ShaderFeatures};
        use wgpu::naga;
        let sets = [ShaderFeatures::NONE, ShaderFeatures { nature: NATURE_CROWN | NATURE_LOD_FADE | NATURE_FOLIAGE, aaa_buildings: AAA_DETAIL, ..ShaderFeatures::NONE }];
        for (k, (fallback, late)) in [(false, false), (true, false), (true, true)].into_iter().enumerate() {
            let src = crate::look::with_shader_features(sets[k % 2], || shader_source(fallback, late));
            assert!(!src.contains("// sf:"), "no marker is left");
            let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("fallback {fallback}, late {late}: {}", e.emit_to_string(&src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("fallback {fallback}, late {late}: {}", e.emit_to_string(&src)));
        }
    }

    #[test]
    fn the_constants_land_in_their_names() {
        let src = shader_source(false, false);
        assert!(src.contains(&format!("const TI_COVER_TEST: f32 = {:?};", impostor_bake::COVER_TEST)));
        assert!(src.contains(&format!("const TI_BARK_CODE: f32 = {:?};", impostor_bake::BARK_CODE)));
        assert!(src.contains(&format!("const TI_BARK_ROUGH: f32 = {BARK_ROUGH:?};")));
        assert!(src.contains(&format!("const TI_LEVELS: u32 = {}u;", impostor_bake::LEVELS)));
    }

    #[test]
    fn the_far_shadow_casters_validate() {
        use wgpu::naga;
        let src = shadow_source();
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    }

    #[test]
    fn the_hand_over_is_the_props_fade_band() {
        let [a, b] = street_band();
        assert_eq!(b, crate::props_lib2::TREE_MID_END_M);
        assert!((b - a - b * crate::props_lib2::FADE_BAND).abs() < 1e-4);
    }
}
