//! (`--car-rt-maps`) The near cars' traced environment maps (agents_rt_probe.wgsl): each frame
//! the cars within `RANGE_M` of the eye (the nearest `SLOTS` of them) trace their own
//! surroundings from the middle of their body, one ray per texel of an octahedral map
//! (`HI` texels a side, about 3 degrees a texel; and `LO`, its 4 x 4 means), against the
//! traced scene: what each direction meets, lit as the traced scene lights it (rt_scene.wgsl
//! `rt_hit_light`), and how much of it is open sky. The paint's lacquer and base coat read
//! their reflection from it (agents_rt_maps.wgsl `ag_rt_map_*`): the street, the facades and
//! the cars round each car where they are, from every side, without the screen's holes
//! and edges, blurred no less than a map's texel (so a body's rippled normals bend a
//! smooth image, not a broken one).
//!
//! Made only with the switch (`AgentsGpu::new` builds it when `ShaderFeatures::car_rt` is on
//! and `agents::car_rt_maps()`); nothing of it exists without it.

use bytemuck::{Pod, Zeroable};
use eo_agents::GpuAgent;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

/// Cars with a map at once, the atlas's columns of maps (agents_rt_common.wgsl `AG_RT_SLOTS`,
/// `AG_RT_COLS`), the maps' sides in texels (`AG_RT_HI`, `AG_RT_LO`) and the reach (m) of the
/// cars that take one (agents_rt_maps.wgsl `AG_RT_END_M`).
pub const SLOTS: u32 = 48;
pub const COLS: u32 = 8;
pub const HI: u32 = 64;
pub const LO: u32 = 16;
pub const RANGE_M: f32 = 60.0;
/// The slot table's width (agents_rt_maps.wgsl `AG_RT_MAP_W`): agent `i` at (i % 256, i / 256).
pub const MAP_W: u32 = 256;
/// No map for this agent (agents_rt_common.wgsl `AG_RT_NONE`).
pub const NONE: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ProbeParams {
    /// x: the slots in use this frame
    counts: [u32; 4],
    /// slot -> agent
    agents: [[u32; 4]; (SLOTS / 4) as usize],
}

pub struct CarProbes {
    params: wgpu::Buffer,
    slots: wgpu::Texture,
    pub slots_view: wgpu::TextureView,
    pub hi_view: wgpu::TextureView,
    pub lo_view: wgpu::TextureView,
    /// group 1 of the maps' compute pipeline (group 0 is the traced scene's)
    pub bgl: wgpu::BindGroupLayout,
    pub bg: wgpu::BindGroup,
    /// which models are cars (eo-agents `CLASS_VEHICLE`)
    vehicle: Vec<bool>,
    used: AtomicU32,
    rows: AtomicU32,
    eye: Mutex<glam::Vec3>,
}

impl CarProbes {
    pub fn new(d: &wgpu::Device, agents: &wgpu::Buffer, models: &wgpu::Buffer, lib_models: &[eo_agents::GpuModel]) -> Self {
        let params = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("car-rt-probe-params"),
            size: std::mem::size_of::<ProbeParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tex = |label: &str, w: u32, h: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let rows = SLOTS.div_ceil(COLS);
        let map = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        let hi = tex("car-rt-probe-hi", COLS * HI, rows * HI, wgpu::TextureFormat::Rgba16Float, map);
        let lo = tex("car-rt-probe-lo", COLS * LO, rows * LO, wgpu::TextureFormat::Rgba16Float, map);
        let slots = tex("car-rt-probe-slots", MAP_W, crate::agents::AGENT_CAPACITY / MAP_W, wgpu::TextureFormat::R32Uint, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        let view = |t: &wgpu::Texture| t.create_view(&Default::default());
        let (hi_view, lo_view, slots_view) = (view(&hi), view(&lo), view(&slots));
        let cs = wgpu::ShaderStages::COMPUTE;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: cs, ty, count: None };
        let storage = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None };
        let store = wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba16Float, view_dimension: wgpu::TextureViewDimension::D2 };
        let bgl = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("car-rt-probe-bgl"),
            entries: &[
                entry(0, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }),
                entry(1, storage),
                entry(2, storage),
                entry(3, store),
                entry(4, store),
            ],
        });
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("car-rt-probe-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: agents.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: models.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&hi_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&lo_view) },
            ],
        });
        let vehicle = lib_models.iter().map(|m| m.class == eo_agents::CLASS_VEHICLE).collect();
        CarProbes { params, slots, slots_view, hi_view, lo_view, bgl, bg, vehicle, used: AtomicU32::new(0), rows: AtomicU32::new(0), eye: Mutex::new(glam::Vec3::splat(f32::MAX)) }
    }

    /// The eye the next `assign` ranks the cars from (the camera's last update).
    pub fn set_eye(&self, eye: glam::Vec3) {
        *self.eye.lock().unwrap() = eye;
    }

    /// With this frame's agents (`AgentsGpu::upload`, the same indices the draw reads): the
    /// nearest cars within the reach take a slot, the slot table says which, the rest none.
    pub fn assign(&self, queue: &wgpu::Queue, agents: &[GpuAgent]) {
        let eye = *self.eye.lock().unwrap();
        let mut near: Vec<(f32, u32)> = agents
            .iter()
            .enumerate()
            .filter(|(_, a)| a.scale > 0.0 && self.vehicle.get(a.model as usize).copied().unwrap_or(false))
            .filter_map(|(i, a)| {
                let d2 = (glam::Vec3::from(a.pos) - eye).length_squared();
                (d2 <= RANGE_M * RANGE_M).then_some((d2, i as u32))
            })
            .collect();
        if near.len() > SLOTS as usize {
            near.select_nth_unstable_by(SLOTS as usize, |a, b| a.0.total_cmp(&b.0));
            near.truncate(SLOTS as usize);
        }
        let mut p = ProbeParams::zeroed();
        p.counts[0] = near.len() as u32;
        for (s, &(_, i)) in near.iter().enumerate() {
            p.agents[s / 4][s % 4] = i;
        }
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
        // the table's rows this frame's agents and last frame's reach (the rest stay NONE)
        let rows = (agents.len() as u32).div_ceil(MAP_W).max(self.rows.load(Ordering::Relaxed)).clamp(1, crate::agents::AGENT_CAPACITY / MAP_W);
        let mut table = vec![NONE; (rows * MAP_W) as usize];
        for (s, &(_, i)) in near.iter().enumerate() {
            if let Some(t) = table.get_mut(i as usize) {
                *t = s as u32;
            }
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &self.slots, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytemuck::cast_slice(&table),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(MAP_W * 4), rows_per_image: Some(rows) },
            wgpu::Extent3d { width: MAP_W, height: rows, depth_or_array_layers: 1 },
        );
        self.rows.store((agents.len() as u32).div_ceil(MAP_W), Ordering::Relaxed);
        self.used.store(near.len() as u32, Ordering::Relaxed);
    }

    /// The maps of this frame's slots (before the city pass; `rt_bg` the traced scene's group).
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, pipeline: &wgpu::ComputePipeline, rt_bg: &wgpu::BindGroup) {
        let n = self.used.load(Ordering::Relaxed);
        if n == 0 || crate::lab::leaves_out(crate::lab::part::CAR_PROBES) {
            return;
        }
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("car-rt-probes"), timestamp_writes: None });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, rt_bg, &[]);
        pass.set_bind_group(1, &self.bg, &[]);
        pass.dispatch_workgroups(HI / 8, HI / 8, n);
    }
}

/// The maps' compute module: the traced scene (group 0, rt_scene.rs `module_source`), the
/// agents' types, the shared tracing code and agents_rt_probe.wgsl (group 1).
pub fn probe_module_source() -> String {
    crate::rt_scene::module_source(&format!(
        "{}\n{}\n{}\n{}",
        crate::wgsl!("agents_types.wgsl"),
        probe_constants_wgsl(),
        crate::wgsl!("agents_rt_common.wgsl"),
        crate::wgsl!("agents_rt_probe.wgsl")
    ))
}

/// The atlas's shape for the shaders (both the maps' module and the cars').
pub fn probe_constants_wgsl() -> String {
    format!(
        "const AG_RT_SLOTS: u32 = {SLOTS}u;\nconst AG_RT_COLS: u32 = {COLS}u;\nconst AG_RT_HI: u32 = {HI}u;\nconst AG_RT_LO: u32 = {LO}u;\nconst AG_RT_MAP_W: u32 = {MAP_W}u;\nconst AG_RT_NONE: u32 = {NONE}u;\n"
    )
}
