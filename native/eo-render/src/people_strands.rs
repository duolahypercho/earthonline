//! True Metal GPU 3D Strand Hair Renderer (`--strand-hair`).
//!
//! Consumes compact binary `.eohair` grooms (`#207`/`#209`) for scalp hair, 3D strand
//! eyebrows, curved 3D eyelashes, and facial stubble/beards:
//! 1. **Compute Skin & Sway (`strand_sim_cs`):** Skins every strand root directly from
//!    the live morphed+skinned LOD0 `hero_out` triangle (`dna_face_skin`) + barycentrics,
//!    integrates damped spring inertia & SF breeze sway with teleport-snap & skull-sphere
//!    collision protection.
//! 2. **Deep Opacity Map (`256x256`, 4 transmittance slabs):** Soft volumetric hair-on-hair
//!    and hair-on-forehead self-shadowing from the key/sun direction.
//! 3. **Camera-Facing Tapered Micro-Ribbon Draw (`strand_core` + `strand_fringe`):**
//!    Minimum `>= 1.15 px` AA width with sub-pixel coverage compensation, distance-based
//!    prefix strand thinning (`100%` 0-6 m -> `50%` 6-11 m -> `25%` 11-16 m -> baked card
//!    proxy > 16 m), Marschner `R / TT / TRT` + Dual-Scattering, and night energy safety.
//!
//! Zero cost (`0` bytes, `0` pipelines, `0` passes) when `HeroPeopleFeatures::strand_hair`
//! is off (`medium` default).

use crate::camera::Camera;
use crate::look::{HDR_FORMAT, LookGpu};
use crate::people_hero::{HERO_MAX_INSTANCES, HeroInstanceData, HeroPeopleFeatures};
use crate::{DEPTH_FORMAT, IDS_FORMAT};
use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use std::sync::Mutex;

pub const STRAND_MAX_JOBS: usize = 256;
pub const STRAND_SIM_VERT_CAP: u32 = 1_835_008; // ~183k live strands @ 10 verts (84 MiB live+prev only when ON; +0 B on medium)
pub const STRAND_DOM_SIZE: u32 = 384;
pub const EOHAIR_MAGIC: [u8; 4] = *b"EOHR";
pub const EOHAIR_VERSION: u32 = 1;

#[inline]
fn pack_f16x4(v: [f32; 4]) -> [u32; 2] {
    let x = crate::people_hero::f32_to_f16_bits(v[0]) as u32;
    let y = crate::people_hero::f32_to_f16_bits(v[1]) as u32;
    let z = crate::people_hero::f32_to_f16_bits(v[2]) as u32;
    let w = crate::people_hero::f32_to_f16_bits(v[3]) as u32;
    [x | (y << 16), z | (w << 16)]
}

/// Two-pass fair-share strand budget allocator for crowded scenes (e.g. 16 simultaneous Phase 2 DNA citizens).
///
/// Each entry in `demands` is `(kind, desired_strands, verts_per_strand)`.
/// - When total demand fits inside `vert_cap`, every job keeps 100% of `desired_strands` (bit-identical to Phase 1!).
/// - When demand exceeds `vert_cap`, tiny essential facial grooms (`eyebrow`/`eyelash`/`stubble`/`beard`) are
///   reserved first (up to 25% of `vert_cap`), and the remaining vertex budget is distributed proportionally across
///   all scalp jobs so NO visible hero is ever truncated bald!
pub fn allocate_fair_strand_budgets(demands: &[(u32, u32, u32)], vert_cap: u32) -> Vec<u32> {
    let n = demands.len();
    if n == 0 || vert_cap == 0 {
        return vec![0; n];
    }
    let mut facial_verts = 0u64;
    let mut scalp_verts = 0u64;
    for &(kind, desired, vps) in demands {
        let v = desired as u64 * vps.max(2) as u64;
        if kind == STRAND_KIND_SCALP {
            scalp_verts += v;
        } else {
            facial_verts += v;
        }
    }
    let total_verts = facial_verts + scalp_verts;
    if total_verts <= vert_cap as u64 {
        return demands.iter().map(|&(_, d, _)| d).collect();
    }

    let facial_cap = (vert_cap as u64 / 4).min(facial_verts);
    let facial_scale = if facial_verts > facial_cap && facial_verts > 0 {
        facial_cap as f64 / facial_verts as f64
    } else {
        1.0
    };
    let mut out = vec![0u32; n];
    let mut used = 0u32;

    // Pass 1: allocate facial detail grooms first (guarantees brows/lashes/beards on every close-up citizen).
    for (i, &(kind, desired, vps)) in demands.iter().enumerate() {
        if kind == STRAND_KIND_SCALP || desired == 0 {
            continue;
        }
        let vps = vps.max(2);
        let target = ((desired as f64 * facial_scale).floor() as u32).clamp(1, desired);
        let rem = vert_cap.saturating_sub(used) / vps;
        let alloc = target.min(rem);
        out[i] = alloc;
        used += alloc * vps;
    }

    // Pass 2: distribute all remaining vertex budget proportionally across every active scalp groom.
    let scalp_rem_cap = vert_cap.saturating_sub(used);
    let scalp_scale = if scalp_verts > 0 {
        (scalp_rem_cap as f64 / scalp_verts as f64).min(1.0)
    } else {
        0.0
    };
    for (i, &(kind, desired, vps)) in demands.iter().enumerate() {
        if kind != STRAND_KIND_SCALP || desired == 0 {
            continue;
        }
        let vps = vps.max(2);
        let target = ((desired as f64 * scalp_scale).floor() as u32).clamp(1, desired);
        let rem = vert_cap.saturating_sub(used) / vps;
        let alloc = target.min(rem);
        out[i] = alloc;
        used += alloc * vps;
    }
    out
}

pub use eo_agents::{
    EOHAIR_KIND_BEARD, EOHAIR_KIND_EYEBROW, EOHAIR_KIND_EYELASH, EOHAIR_KIND_SCALP, EOHAIR_KIND_STUBBLE,
    EoHairStrand, HeroStrandGroom, HeroStrandInstance,
};

pub const STRAND_KIND_SCALP: u32 = EOHAIR_KIND_SCALP;
pub const STRAND_KIND_EYEBROW: u32 = EOHAIR_KIND_EYEBROW;
pub const STRAND_KIND_EYELASH: u32 = EOHAIR_KIND_EYELASH;
pub const STRAND_KIND_STUBBLE: u32 = EOHAIR_KIND_STUBBLE;
pub const STRAND_KIND_BEARD: u32 = EOHAIR_KIND_BEARD;

/// CPU groom payload uploaded into the contiguous GPU strand catalog.
#[derive(Clone, Debug, Default)]
pub struct StrandGroomInput {
    pub kind: u32,
    pub flags: u32,
    pub verts_per_strand: u32,
    pub default_color_lin: [f32; 3],
    pub strands: Vec<EoHairStrand>,
    pub control_verts: Vec<[f32; 4]>,
}

impl From<&HeroStrandGroom> for StrandGroomInput {
    fn from(g: &HeroStrandGroom) -> Self {
        Self {
            kind: g.kind,
            flags: g.flags,
            verts_per_strand: g.verts_per_strand,
            default_color_lin: g.default_color_lin,
            strands: g.strands.clone(),
            control_verts: g.control_verts.clone(),
        }
    }
}

/// Parse a binary `.eohair` file matching the locked `#207` format (accepting 64, 72, or 80 byte header).
pub fn parse_eohair(bytes: &[u8]) -> Result<StrandGroomInput> {
    if bytes.len() < 64 {
        bail!("eohair truncated: {} bytes < 64 header", bytes.len());
    }
    if bytes[0..4] != EOHAIR_MAGIC {
        bail!("eohair bad magic: {:?}", &bytes[0..4]);
    }
    let u32_at = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    let f32_at = |off: usize| f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
    let version = u32_at(4);
    if version != EOHAIR_VERSION {
        bail!("eohair unsupported version {version} (expected {EOHAIR_VERSION})");
    }
    let kind = u32_at(8);
    let flags = u32_at(12);
    let strand_count = u32_at(16) as usize;
    let verts_per_strand = u32_at(20);
    if verts_per_strand < 2 || verts_per_strand > 16 {
        bail!("eohair invalid verts_per_strand={verts_per_strand} (expected 2..=16)");
    }
    let strands_bytes = strand_count * 32;
    let verts_count = strand_count * verts_per_strand as usize;
    let verts_bytes = verts_count * 16;
    let body_bytes = strands_bytes + verts_bytes;
    let (hdr_len, default_color_lin) = if bytes.len() == 64 + body_bytes {
        let r = f32_at(56);
        let g = f32_at(60);
        let c = if r.is_finite() && g.is_finite() && (0.0..=2.0).contains(&r) && (0.0..=2.0).contains(&g) {
            [r, g, (g * 0.72).clamp(0.0, 1.0)]
        } else {
            [0.14, 0.09, 0.06]
        };
        (64usize, c)
    } else if bytes.len() == 72 + body_bytes || bytes.len() == 80 + body_bytes {
        (bytes.len() - body_bytes, [f32_at(56), f32_at(60), f32_at(64)])
    } else {
        bail!("eohair size mismatch: {} bytes for {} strands x {} verts (body {body_bytes})", bytes.len(), strand_count, verts_per_strand);
    };
    let mut strands = vec![EoHairStrand::default(); strand_count];
    bytemuck::cast_slice_mut(&mut strands).copy_from_slice(&bytes[hdr_len..hdr_len + strands_bytes]);
    let mut control_verts = vec![[0.0f32; 4]; verts_count];
    bytemuck::cast_slice_mut(&mut control_verts).copy_from_slice(&bytes[hdr_len + strands_bytes..hdr_len + body_bytes]);
    Ok(StrandGroomInput { kind, flags, verts_per_strand, default_color_lin, strands, control_verts })
}

/// Smooth distance strand-thinning fraction in `[0.0 ..= 1.0]` (`100%` 0-6 m -> `50%` 6-11 m ->
/// `25%` 11-16 m -> `0%` > 16 m for scalp hair; tighter range for brows/lashes/stubble/beards).
pub fn strand_keep_ratio(dist_m: f32, kind: u32) -> f32 {
    if !dist_m.is_finite() || dist_m < 0.0 {
        return 0.0;
    }
    if kind == STRAND_KIND_SCALP {
        if dist_m <= 6.0 {
            1.0
        } else if dist_m <= 11.0 {
            let t = (dist_m - 6.0) / 5.0;
            1.0 - 0.50 * t
        } else if dist_m <= 16.0 {
            let t = (dist_m - 11.0) / 5.0;
            0.50 - 0.25 * t
        } else {
            0.0
        }
    } else if dist_m <= 4.5 {
        1.0
    } else if dist_m <= 9.5 {
        let t = (dist_m - 4.5) / 5.0;
        1.0 - 0.65 * t
    } else {
        0.0
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct StrandJobGpu {
    hero_slot: u32,
    hero_dst_base: u32,
    face_first_index: u32,
    src_strand_base: u32,
    src_vert_base: u32,
    dst_vert_base: u32,
    active_strands: u32,
    verts_per_strand: u32,
    params: [f32; 4],
    color_tint: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<StrandJobGpu>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct StrandSimUniform {
    counts: [u32; 4],
    wind_time: [f32; 4],
    phys: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct HeroStrandDomUniform {
    pub light_vp: [[f32; 4]; 4],
    pub params: [f32; 4],
    pub bounds: [f32; 4],
}
const _: () = assert!(std::mem::size_of::<HeroStrandDomUniform>() == 96);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct StrandDrawUniform {
    screen: [f32; 4],
}

#[derive(Clone, Copy, Debug)]
struct GroomMeta {
    kind: u32,
    strand_offset: u32,
    strand_count: u32,
    vert_offset: u32,
    verts_per_strand: u32,
    default_color_lin: [f32; 3],
}

#[derive(Clone, Copy, Debug)]
struct ActiveDraw {
    job_idx: u32,
    hero_slot: u32,
    active_strands: u32,
    vert_count: u32,
    dom_vert_count: u32,
    casts_dom: bool,
}

fn preprocess_ifdef(src: &str, key: &str) -> String {
    let start_tag = format!("#ifdef_{key}");
    let mut out = String::with_capacity(src.len());
    let mut active = true;
    for line in src.lines() {
        let t = line.trim();
        if t.starts_with("#ifdef_") {
            active = t == start_tag;
            continue;
        }
        if t.starts_with("#endif_") {
            active = true;
            continue;
        }
        if active {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

pub fn sim_shader_source() -> String {
    preprocess_ifdef(include_str!("people_hero_strands.wgsl"), "sim")
}

pub fn dom_shader_source() -> String {
    preprocess_ifdef(include_str!("people_hero_strands.wgsl"), "dom")
}

pub fn draw_shader_source(features: HeroPeopleFeatures, debug_ids: bool) -> String {
    let header = format!(
        "{}\n{}\n{}\n{}\n",
        crate::look::look_common_source(),
        features.wgsl_consts(),
        include_str!("people_hero_common.wgsl"),
        crate::people_hero::hero_ambient_source(),
    );
    let body = preprocess_ifdef(include_str!("people_hero_strands.wgsl"), "draw");
    let ids = if debug_ids {
        "\nstruct HeroIdsOut { @location(0) color: vec4<f32>, @location(1) ids: vec2<u32> };\n\
         @fragment fn strand_core_fs_ids(in: StrandVertOut) -> HeroIdsOut { var o: HeroIdsOut; o.color = strand_core_eval(in); o.ids = vec2<u32>(0xffffffffu, 0xffffffffu); return o; }\n\
         @fragment fn strand_fringe_fs_ids(in: StrandVertOut) -> HeroIdsOut { var o: HeroIdsOut; o.color = strand_fringe_eval(in); o.ids = vec2<u32>(0xffffffffu, 0xffffffffu); return o; }\n"
    } else {
        ""
    };
    format!("{header}{body}\n{ids}")
}

struct CatalogBuffers {
    _strands: wgpu::Buffer,
    _control_verts: wgpu::Buffer,
    grooms: Vec<GroomMeta>,
    sim_bg: wgpu::BindGroup,
    draw_bg: wgpu::BindGroup,
}

struct FrameState {
    total_strands: u32,
    active_draws: Vec<ActiveDraw>,
    dom_active: bool,
    frame_index: u32,
    last_cam: Option<Vec3>,
}

pub struct PeopleStrandsGpu {
    sim_bgl: wgpu::BindGroupLayout,
    sim_pipe: wgpu::ComputePipeline,
    dom_depth_pipe: wgpu::RenderPipeline,
    dom_depth_bg: wgpu::BindGroup,
    dom_accum_pipe: wgpu::RenderPipeline,
    dom_accum_bg: wgpu::BindGroup,
    draw_bgl: wgpu::BindGroupLayout,
    core_pipe: wgpu::RenderPipeline,
    fringe_pipe: wgpu::RenderPipeline,
    core_ids_pipe: Option<wgpu::RenderPipeline>,
    fringe_ids_pipe: Option<wgpu::RenderPipeline>,

    sim_u_buf: wgpu::Buffer,
    jobs_buf: wgpu::Buffer,
    live_verts_buf: wgpu::Buffer,
    prev_pos_buf: wgpu::Buffer,
    pub dom_u_buf: wgpu::Buffer,
    draw_u_buf: wgpu::Buffer,

    _dom_depth_tex: wgpu::Texture,
    pub dom_depth_view: wgpu::TextureView,
    _dom_slab_tex: wgpu::Texture,
    pub dom_slab_view: wgpu::TextureView,

    hero_out_buf: wgpu::Buffer,
    ag_indices_buf: wgpu::Buffer,
    hero_instances_buf: wgpu::Buffer,

    catalog: Mutex<CatalogBuffers>,
    state: Mutex<FrameState>,
    pub bytes: u64,
}

impl PeopleStrandsGpu {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d: &wgpu::Device,
        q: &wgpu::Queue,
        features: HeroPeopleFeatures,
        hero_bgl: &wgpu::BindGroupLayout,
        look_bgl: &wgpu::BindGroupLayout,
        hero_out_buf: &wgpu::Buffer,
        ag_indices_buf: &wgpu::Buffer,
        hero_instances_buf: &wgpu::Buffer,
        sample_count: u32,
        debug_ids: bool,
    ) -> Self {
        let cs = wgpu::ShaderStages::COMPUTE;
        let vs = wgpu::ShaderStages::VERTEX;
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let storage_ro = |b, vis| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: vis,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let storage_rw = |b, vis| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: vis,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let uniform = |b, vis| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: vis,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };

        let sim_u_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hero-strands-sim-u"),
            size: std::mem::size_of::<StrandSimUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let jobs_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hero-strands-jobs"),
            size: (STRAND_MAX_JOBS * std::mem::size_of::<StrandJobGpu>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let live_bytes = STRAND_SIM_VERT_CAP as u64 * 32;
        let live_verts_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hero-strands-live"),
            size: live_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let prev_bytes = STRAND_SIM_VERT_CAP as u64 * 16;
        let prev_pos_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hero-strands-prev"),
            size: prev_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dom_u_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hero-strands-dom-u"),
            size: std::mem::size_of::<HeroStrandDomUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        q.write_buffer(&dom_u_buf, 0, bytemuck::bytes_of(&HeroStrandDomUniform::default()));
        let draw_u_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hero-strands-draw-u"),
            size: std::mem::size_of::<StrandDrawUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let dom_depth_tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("hero-strands-dom-depth"),
            size: wgpu::Extent3d { width: STRAND_DOM_SIZE, height: STRAND_DOM_SIZE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dom_depth_view = dom_depth_tex.create_view(&Default::default());
        let dom_slab_tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("hero-strands-dom-slab"),
            size: wgpu::Extent3d { width: STRAND_DOM_SIZE, height: STRAND_DOM_SIZE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dom_slab_view = dom_slab_tex.create_view(&Default::default());

        // 1. Compute simulation pipeline (`strand_sim_cs`)
        let sim_mod = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("people_hero_strands_sim.wgsl"),
            source: wgpu::ShaderSource::Wgsl(sim_shader_source().into()),
        });
        let sim_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hero-strands-sim-bgl"),
            entries: &[
                uniform(0, cs),
                storage_ro(1, cs),
                storage_ro(2, cs),
                storage_ro(3, cs),
                storage_ro(4, cs),
                storage_ro(5, cs),
                storage_ro(6, cs),
                storage_rw(7, cs),
                storage_rw(8, cs),
            ],
        });
        let sim_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hero-strands-sim-layout"), bind_group_layouts: &[Some(&sim_bgl)], immediate_size: 0 });
        let sim_pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("hero-strands-sim"),
            layout: Some(&sim_layout),
            module: &sim_mod,
            entry_point: Some("strand_sim_cs"),
            compilation_options: Default::default(),
            cache: None,
        });

        // 2. Deep Opacity Map (`256x256` depth + 4-layer additive transmittance slab)
        let dom_mod = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("people_hero_strands_dom.wgsl"),
            source: wgpu::ShaderSource::Wgsl(dom_shader_source().into()),
        });
        let dom_depth_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hero-strands-dom-depth-bgl"),
            entries: &[uniform(0, vs), storage_ro(1, vs), storage_ro(2, vs)],
        });
        let dom_depth_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hero-strands-dom-depth-layout"), bind_group_layouts: &[Some(&dom_depth_bgl)], immediate_size: 0 });
        let dom_depth_pipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hero-strands-dom-depth"),
            layout: Some(&dom_depth_layout),
            vertex: wgpu::VertexState { module: &dom_mod, entry_point: Some("strand_dom_depth_vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        let dom_depth_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hero-strands-dom-depth-bg"),
            layout: &dom_depth_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dom_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: jobs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: live_verts_buf.as_entire_binding() },
            ],
        });

        let dom_accum_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hero-strands-dom-accum-bgl"),
            entries: &[
                uniform(0, vf),
                storage_ro(1, vs),
                storage_ro(2, vs),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: None,
                },
            ],
        });
        let dom_accum_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("hero-strands-dom-accum-layout"), bind_group_layouts: &[Some(&dom_accum_bgl)], immediate_size: 0 });
        let dom_accum_pipe = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("hero-strands-dom-accum"),
            layout: Some(&dom_accum_layout),
            vertex: wgpu::VertexState { module: &dom_mod, entry_point: Some("strand_dom_accum_vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &dom_mod,
                entry_point: Some("strand_dom_accum_fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
                        alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let dom_accum_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hero-strands-dom-accum-bg"),
            layout: &dom_accum_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: dom_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: jobs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: live_verts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&dom_depth_view) },
            ],
        });

        // 3. Camera-facing tapered micro-ribbon Marschner draw pipelines (`core` + `fringe`)
        let draw_mod = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("people_hero_strands_draw.wgsl"),
            source: wgpu::ShaderSource::Wgsl(draw_shader_source(features, debug_ids).into()),
        });
        let draw_bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("hero-strands-draw-bgl"),
            entries: &[storage_ro(0, vs), storage_ro(1, vs), storage_ro(2, vs), uniform(3, vf)],
        });
        let draw_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("hero-strands-draw-layout"),
            bind_group_layouts: &[Some(hero_bgl), Some(look_bgl), Some(&draw_bgl)],
            immediate_size: 0,
        });
        let make_draw_pipe = |label: &str, fs: &str, blend: Option<wgpu::BlendState>, depth_write: bool, cmp: wgpu::CompareFunction, ids: bool| {
            let mut targets = vec![Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend, write_mask: wgpu::ColorWrites::ALL })];
            if ids {
                targets.push(Some(wgpu::ColorTargetState { format: IDS_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL }));
            }
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&draw_layout),
                vertex: wgpu::VertexState { module: &draw_mod, entry_point: Some("strand_draw_vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(cmp),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState { count: sample_count, ..Default::default() },
                fragment: Some(wgpu::FragmentState { module: &draw_mod, entry_point: Some(fs), compilation_options: Default::default(), targets: &targets }),
                multiview_mask: None,
                cache: None,
            })
        };
        let core_pipe = make_draw_pipe("hero-strands-core", "strand_core_fs", None, true, wgpu::CompareFunction::Greater, false);
        let fringe_pipe = make_draw_pipe("hero-strands-fringe", "strand_fringe_fs", Some(wgpu::BlendState::ALPHA_BLENDING), false, wgpu::CompareFunction::GreaterEqual, false);
        let core_ids_pipe = debug_ids.then(|| make_draw_pipe("hero-strands-core-ids", "strand_core_fs_ids", None, true, wgpu::CompareFunction::Greater, true));
        let fringe_ids_pipe = debug_ids.then(|| make_draw_pipe("hero-strands-fringe-ids", "strand_fringe_fs_ids", Some(wgpu::BlendState::ALPHA_BLENDING), false, wgpu::CompareFunction::GreaterEqual, true));

        let empty_cat = Self::build_catalog_buffers(
            d,
            q,
            &sim_bgl,
            &draw_bgl,
            &sim_u_buf,
            &jobs_buf,
            hero_out_buf,
            ag_indices_buf,
            hero_instances_buf,
            &live_verts_buf,
            &prev_pos_buf,
            &draw_u_buf,
            &[],
        );
        let dom_bytes = (STRAND_DOM_SIZE as u64).pow(2) * (4 + 8);
        let bytes = live_bytes + prev_bytes + dom_bytes + (STRAND_MAX_JOBS * 64) as u64;

        Self {
            sim_bgl,
            sim_pipe,
            dom_depth_pipe,
            dom_depth_bg,
            dom_accum_pipe,
            dom_accum_bg,
            draw_bgl,
            core_pipe,
            fringe_pipe,
            core_ids_pipe,
            fringe_ids_pipe,
            sim_u_buf,
            jobs_buf,
            live_verts_buf,
            prev_pos_buf,
            dom_u_buf,
            draw_u_buf,
            _dom_depth_tex: dom_depth_tex,
            dom_depth_view,
            _dom_slab_tex: dom_slab_tex,
            dom_slab_view,
            hero_out_buf: hero_out_buf.clone(),
            ag_indices_buf: ag_indices_buf.clone(),
            hero_instances_buf: hero_instances_buf.clone(),
            catalog: Mutex::new(empty_cat),
            state: Mutex::new(FrameState { total_strands: 0, active_draws: Vec::new(), dom_active: false, frame_index: 0, last_cam: None }),
            bytes,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_catalog_buffers(
        d: &wgpu::Device,
        q: &wgpu::Queue,
        sim_bgl: &wgpu::BindGroupLayout,
        draw_bgl: &wgpu::BindGroupLayout,
        sim_u_buf: &wgpu::Buffer,
        jobs_buf: &wgpu::Buffer,
        hero_out_buf: &wgpu::Buffer,
        ag_indices_buf: &wgpu::Buffer,
        hero_instances_buf: &wgpu::Buffer,
        live_verts_buf: &wgpu::Buffer,
        prev_pos_buf: &wgpu::Buffer,
        draw_u_buf: &wgpu::Buffer,
        grooms: &[StrandGroomInput],
    ) -> CatalogBuffers {
        let mut all_strands: Vec<EoHairStrand> = Vec::new();
        let mut all_verts: Vec<[u32; 2]> = Vec::new();
        let mut meta = Vec::with_capacity(grooms.len());
        let max_bind = d.limits().max_storage_buffer_binding_size as usize;
        let max_strands_cap = (max_bind / std::mem::size_of::<EoHairStrand>()).max(1);
        let max_verts_cap = (max_bind / std::mem::size_of::<[u32; 2]>()).max(2);
        for g in grooms {
            let s_off = all_strands.len() as u32;
            let v_off = all_verts.len() as u32;
            let vps = g.verts_per_strand.clamp(2, 16);
            let max_s_here = max_strands_cap.saturating_sub(all_strands.len());
            let max_v_here = max_verts_cap.saturating_sub(all_verts.len()) / vps as usize;
            let s_cnt = g.strands.len().min(g.control_verts.len() / vps as usize).min(max_s_here).min(max_v_here);
            all_strands.extend_from_slice(&g.strands[..s_cnt]);
            all_verts.reserve(s_cnt * vps as usize);
            for &cv in &g.control_verts[..s_cnt * vps as usize] {
                all_verts.push(pack_f16x4(cv));
            }
            meta.push(GroomMeta {
                kind: g.kind,
                strand_offset: s_off,
                strand_count: s_cnt as u32,
                vert_offset: v_off,
                verts_per_strand: vps,
                default_color_lin: g.default_color_lin,
            });
        }
        if all_strands.is_empty() {
            all_strands.push(EoHairStrand::default());
        }
        if all_verts.is_empty() {
            all_verts.push(pack_f16x4([0.0; 4]));
            all_verts.push(pack_f16x4([0.0, 0.0, 0.01, 1.0]));
        }
        let strands_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hero-strands-cat"),
            size: (all_strands.len() * std::mem::size_of::<EoHairStrand>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        q.write_buffer(&strands_buf, 0, bytemuck::cast_slice(&all_strands));
        let verts_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hero-strands-cverts"),
            size: (all_verts.len() * std::mem::size_of::<[u32; 2]>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        q.write_buffer(&verts_buf, 0, bytemuck::cast_slice(&all_verts));

        let sim_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hero-strands-sim-bg"),
            layout: sim_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: sim_u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: jobs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: strands_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: verts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: hero_out_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: ag_indices_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: hero_instances_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: live_verts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: prev_pos_buf.as_entire_binding() },
            ],
        });
        let draw_bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hero-strands-draw-bg"),
            layout: draw_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: jobs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: strands_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: live_verts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: draw_u_buf.as_entire_binding() },
            ],
        });
        CatalogBuffers { _strands: strands_buf, _control_verts: verts_buf, grooms: meta, sim_bg, draw_bg }
    }

    /// Replace the uploaded `.eohair` strand groom catalog.
    pub fn upload_grooms(&self, d: &wgpu::Device, q: &wgpu::Queue, grooms: &[StrandGroomInput]) {
        let cat = Self::build_catalog_buffers(
            d,
            q,
            &self.sim_bgl,
            &self.draw_bgl,
            &self.sim_u_buf,
            &self.jobs_buf,
            &self.hero_out_buf,
            &self.ag_indices_buf,
            &self.hero_instances_buf,
            &self.live_verts_buf,
            &self.prev_pos_buf,
            &self.draw_u_buf,
            grooms,
        );
        *self.catalog.lock().unwrap() = cat;
    }

    /// Replace the uploaded catalog directly from `eo_agents::HeroStrandGroom` entries.
    pub fn upload_hero_grooms(&self, d: &wgpu::Device, q: &wgpu::Queue, grooms: &[HeroStrandGroom]) {
        let inputs: Vec<StrandGroomInput> = grooms.iter().map(StrandGroomInput::from).collect();
        self.upload_grooms(d, q, &inputs);
    }

    pub fn groom_count(&self) -> usize {
        self.catalog.lock().unwrap().grooms.len()
    }

    pub fn has_active_strands(&self) -> bool {
        self.state.lock().unwrap().total_strands > 0
    }

    /// Snapshot of active `(hero_slot, active_strands)` jobs scheduled for the current frame.
    pub fn active_job_strands(&self) -> Vec<(u32, u32)> {
        self.state.lock().unwrap().active_draws.iter().map(|d| (d.hero_slot, d.active_strands)).collect()
    }

    /// Build per-frame distance-thinned fair-share strand jobs, DOM light frustum, and uniforms.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_frame(
        &self,
        q: &wgpu::Queue,
        cam: &Camera,
        key_dir: Vec3,
        wind_xy_gust: [f32; 3],
        time_sec: f32,
        dt_sec: f32,
        screen_wh: (u32, u32),
        hero_instances: &[HeroInstanceData],
        hero_dst_bases: &[u32],
        strand_instances: &[HeroStrandInstance],
    ) {
        let cat = self.catalog.lock().unwrap();
        let mut st = self.state.lock().unwrap();
        st.frame_index = st.frame_index.wrapping_add(1);
        let reset_snap = st.last_cam.is_none_or(|p| p.distance(cam.eye) > 8.0);
        st.last_cam = Some(cam.eye);
        st.active_draws.clear();
        st.total_strands = 0;
        st.dom_active = false;

        if strand_instances.is_empty() || cat.grooms.is_empty() || hero_instances.is_empty() {
            q.write_buffer(&self.dom_u_buf, 0, bytemuck::bytes_of(&HeroStrandDomUniform::default()));
            return;
        }

        // Pass 1: gather all eligible in-range grooms and their distance-LOD desired counts.
        struct PendingJob {
            si: HeroStrandInstance,
            slot: usize,
            g: GroomMeta,
            scale: f32,
            head_pos: Vec3,
            dist_m: f32,
            keep: f32,
            desired: u32,
        }
        let mut pending: Vec<PendingJob> = Vec::with_capacity(strand_instances.len().min(STRAND_MAX_JOBS));
        let mut demands: Vec<(u32, u32, u32)> = Vec::with_capacity(strand_instances.len().min(STRAND_MAX_JOBS));
        for &si in strand_instances {
            if pending.len() >= STRAND_MAX_JOBS {
                break;
            }
            let slot = si.hero_slot as usize;
            let gid = si.groom_id as usize;
            if slot >= hero_instances.len() || slot >= hero_dst_bases.len() || slot >= HERO_MAX_INSTANCES || gid >= cat.grooms.len() {
                continue;
            }
            let inst = hero_instances[slot];
            let g = cat.grooms[gid];
            if g.strand_count == 0 {
                continue;
            }
            let scale = inst.pos_scale[3].max(0.25);
            let head_pos = Vec3::from_slice(&inst.pos_scale[0..3]) + Vec3::new(0.0, 1.58 * scale, 0.0);
            let dist_m = head_pos.distance(cam.eye);
            let keep = strand_keep_ratio(dist_m, g.kind);
            if keep <= 0.0 {
                continue;
            }
            let desired = ((g.strand_count as f32 * keep).ceil() as u32).min(g.strand_count);
            if desired == 0 {
                continue;
            }
            demands.push((g.kind, desired, g.verts_per_strand));
            pending.push(PendingJob { si, slot, g, scale, head_pos, dist_m, keep, desired });
        }

        if pending.is_empty() {
            q.write_buffer(&self.dom_u_buf, 0, bytemuck::bytes_of(&HeroStrandDomUniform::default()));
            return;
        }

        // Pass 2: fair-share vertex allocation (100% pass-through when total <= STRAND_SIM_VERT_CAP;
        // proportional scalp scaling + full facial reservation when 12–16+ heroes crowd close-up!).
        let allocs = allocate_fair_strand_budgets(&demands, STRAND_SIM_VERT_CAP);

        let mut jobs: Vec<StrandJobGpu> = Vec::with_capacity(pending.len());
        let mut dst_vert_cursor = 0u32;
        let mut cluster_min = Vec3::splat(f32::INFINITY);
        let mut cluster_max = Vec3::splat(f32::NEG_INFINITY);
        let mut has_dom_casters = false;

        for (pj, &active_raw) in pending.iter().zip(&allocs) {
            let rem = STRAND_SIM_VERT_CAP.saturating_sub(dst_vert_cursor) / pj.g.verts_per_strand;
            let active = active_raw.min(pj.g.strand_count).min(rem);
            if active == 0 {
                continue;
            }
            let inst = hero_instances[pj.slot];
            let eff_keep = pj.keep * (active as f32 / pj.desired.max(1) as f32);
            let rad_lod_scale = (1.0 / eff_keep.clamp(0.16, 1.0).sqrt()).min(2.2);
            let tint = if pj.si.color_tint[3] > 0.01 {
                [pj.si.color_tint[0], pj.si.color_tint[1], pj.si.color_tint[2], pj.si.color_tint[3]]
            } else {
                [pj.g.default_color_lin[0], pj.g.default_color_lin[1], pj.g.default_color_lin[2], 1.0]
            };
            let job_idx = jobs.len() as u32;
            jobs.push(StrandJobGpu {
                hero_slot: pj.si.hero_slot,
                hero_dst_base: hero_dst_bases[pj.slot],
                face_first_index: pj.si.face_first_index,
                src_strand_base: pj.g.strand_offset,
                src_vert_base: pj.g.vert_offset,
                dst_vert_base: dst_vert_cursor,
                active_strands: active,
                verts_per_strand: pj.g.verts_per_strand,
                params: [pj.g.kind as f32, rad_lod_scale, inst.hair_dynamics[3], pj.dist_m],
                color_tint: tint,
            });
            dst_vert_cursor += active * pj.g.verts_per_strand;
            st.total_strands += active;

            let casts_dom = pj.g.kind == STRAND_KIND_SCALP || pj.g.kind == STRAND_KIND_BEARD;
            if casts_dom && pj.dist_m <= 14.0 {
                let pad = Vec3::splat(0.32 * pj.scale);
                cluster_min = cluster_min.min(pj.head_pos - pad);
                cluster_max = cluster_max.max(pj.head_pos + pad);
                has_dom_casters = true;
            }
            let segs = pj.g.verts_per_strand - 1;
            st.active_draws.push(ActiveDraw {
                job_idx,
                hero_slot: pj.si.hero_slot,
                active_strands: active,
                vert_count: active * segs * 6,
                dom_vert_count: active.div_ceil(2) * segs * 6,
                casts_dom,
            });
        }

        if jobs.is_empty() {
            q.write_buffer(&self.dom_u_buf, 0, bytemuck::bytes_of(&HeroStrandDomUniform::default()));
            return;
        }
        q.write_buffer(&self.jobs_buf, 0, bytemuck::cast_slice(&jobs));

        let sim_u = StrandSimUniform {
            counts: [jobs.len() as u32, st.total_strands, st.frame_index, reset_snap as u32],
            wind_time: [wind_xy_gust[0], wind_xy_gust[1], wind_xy_gust[2], time_sec],
            phys: [dt_sec.clamp(0.001, 0.05), 14.0, 9.81, 0.0],
        };
        q.write_buffer(&self.sim_u_buf, 0, bytemuck::bytes_of(&sim_u));

        let h = screen_wh.1.max(1) as f32;
        let w = screen_wh.0.max(1) as f32;
        let focal_y = 0.5 * h / (cam.fov_y_deg.to_radians() * 0.5).tan().max(1e-3);
        q.write_buffer(&self.draw_u_buf, 0, bytemuck::bytes_of(&StrandDrawUniform { screen: [w, h, focal_y, 0.48] }));

        // Tight orthographic Deep Opacity Map frustum fitted around active close-up hero cluster (covers wide 16-hero lineups)
        if has_dom_casters && cluster_min.x.is_finite() {
            let center = 0.5 * (cluster_min + cluster_max);
            let radius = (0.5 * (cluster_max - cluster_min)).length().clamp(0.45, 8.5);
            let l_dir = key_dir.normalize_or(Vec3::new(0.3, 0.9, 0.3));
            let up = if l_dir.y.abs() > 0.92 { Vec3::X } else { Vec3::Y };
            let near = 0.05f32;
            let far = radius * 2.4;
            let span = (far - near).max(0.1);
            let eye = center + l_dir * (radius * 1.2);
            let fwd = -l_dir;
            let right = fwd.cross(up).normalize_or(Vec3::X);
            let cam_up = right.cross(fwd);
            let inv_r = 1.0 / radius;
            let inv_s = 1.0 / span;
            let light_vp = Mat4::from_rows(
                glam::Vec4::new(right.x * inv_r, right.y * inv_r, right.z * inv_r, -eye.dot(right) * inv_r),
                glam::Vec4::new(cam_up.x * inv_r, cam_up.y * inv_r, cam_up.z * inv_r, -eye.dot(cam_up) * inv_r),
                glam::Vec4::new(fwd.x * inv_s, fwd.y * inv_s, fwd.z * inv_s, -(eye.dot(fwd) + near) * inv_s),
                glam::Vec4::new(0.0, 0.0, 0.0, 1.0),
            );
            let dom_u = HeroStrandDomUniform {
                light_vp: light_vp.to_cols_array_2d(),
                params: [span, 1.35, 1.0, 2.0 / STRAND_DOM_SIZE as f32],
                bounds: [center.x, center.y, center.z, radius],
            };
            q.write_buffer(&self.dom_u_buf, 0, bytemuck::bytes_of(&dom_u));
            st.dom_active = true;
        } else {
            q.write_buffer(&self.dom_u_buf, 0, bytemuck::bytes_of(&HeroStrandDomUniform::default()));
        }
    }

    /// Encode compute strand skinning/sway + 256x256 4-layer Deep Opacity Map pass.
    pub fn encode_sim_and_dom(&self, enc: &mut wgpu::CommandEncoder) {
        let (total_strands, dom_active, draws) = {
            let st = self.state.lock().unwrap();
            (st.total_strands, st.dom_active, st.active_draws.clone())
        };
        if total_strands == 0 {
            return;
        }
        {
            let cat = self.catalog.lock().unwrap();
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("hero-strands-sim"), timestamp_writes: None });
            cpass.set_pipeline(&self.sim_pipe);
            cpass.set_bind_group(0, &cat.sim_bg, &[]);
            cpass.dispatch_workgroups(total_strands.div_ceil(64), 1, 1);
        }
        if !dom_active {
            return;
        }
        // Pass B1: Light-space nearest-hair depth pre-pass (`Depth32Float`, `Less`)
        {
            let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hero-strands-dom-depth"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.dom_depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&self.dom_depth_pipe);
            rpass.set_bind_group(0, &self.dom_depth_bg, &[]);
            for d in &draws {
                if d.casts_dom && d.dom_vert_count > 0 {
                    rpass.draw(0..d.dom_vert_count, d.job_idx..d.job_idx + 1);
                }
            }
        }
        // Pass B2: Additive 4-slab optical density accumulation (`Rgba16Float`, `ADD`)
        {
            let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hero-strands-dom-accum"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.dom_slab_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&self.dom_accum_pipe);
            rpass.set_bind_group(0, &self.dom_accum_bg, &[]);
            for d in &draws {
                if d.casts_dom && d.dom_vert_count > 0 {
                    rpass.draw(0..d.dom_vert_count, d.job_idx..d.job_idx + 1);
                }
            }
        }
    }

    /// Pass C1: Opaque core strand depth+color pass (runs inside city pass, `depth_write = true`).
    pub fn draw_core(&self, pass: &mut wgpu::RenderPass<'_>, hero_bg: &wgpu::BindGroup, look: &LookGpu, debug_ids: bool) {
        let draws = self.state.lock().unwrap().active_draws.clone();
        if draws.is_empty() {
            return;
        }
        let cat = self.catalog.lock().unwrap();
        let pipe = if debug_ids { self.core_ids_pipe.as_ref().unwrap_or(&self.core_pipe) } else { &self.core_pipe };
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, hero_bg, &[]);
        look.bind_main(pass);
        pass.set_bind_group(2, &cat.draw_bg, &[]);
        for d in &draws {
            if d.vert_count > 0 {
                pass.draw(0..d.vert_count, d.job_idx..d.job_idx + 1);
            }
        }
    }

    /// Pass C2: Feathered antialiased strand edges & tips (runs AFTER `ssss_v_fs` with `ALPHA_BLENDING`).
    pub fn draw_fringe(&self, pass: &mut wgpu::RenderPass<'_>, hero_bg: &wgpu::BindGroup, look: &LookGpu, debug_ids: bool) {
        let draws = self.state.lock().unwrap().active_draws.clone();
        if draws.is_empty() {
            return;
        }
        let cat = self.catalog.lock().unwrap();
        let pipe = if debug_ids { self.fringe_ids_pipe.as_ref().unwrap_or(&self.fringe_pipe) } else { &self.fringe_pipe };
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, hero_bg, &[]);
        look.bind_main(pass);
        pass.set_bind_group(2, &cat.draw_bg, &[]);
        for d in &draws {
            if d.vert_count > 0 {
                pass.draw(0..d.vert_count, d.job_idx..d.job_idx + 1);
            }
        }
    }

    pub fn live_verts_buf(&self) -> &wgpu::Buffer {
        &self.live_verts_buf
    }
}
