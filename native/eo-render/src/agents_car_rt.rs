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
//! (`--car-rt-maps-in-view`) Only a car that the camera sees reads its map, so the cars
//! outside the view keep their slots and trace nothing. `--car-sharp-reflections` turns it on.
//!
//! (`--car-rt-maps-sealed`) Deep under a station's roof slab (`SkyGpu::underground_roof_cut_y`,
//! the cut the city's own cull takes there) no pixel of a car above the roof can be seen, and only
//! a car's own pixels read its map (hits on cars are lit by the traced scene, not from a map): such
//! cars keep their slots and trace nothing. The flag falls on the way up while the eye is still
//! under the concourse floor, and the maps are traced in the frame it falls, before the draw.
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

pub const IN_VIEW_SWITCHES: [&str; 2] = ["--car-rt-maps-in-view", "--no-car-rt-maps-in-view"];

pub fn in_view_in(args: &[String]) -> Option<bool> {
    crate::facade::given_switch(args, IN_VIEW_SWITCHES[0], IN_VIEW_SWITCHES[1])
}

fn in_view_only() -> bool {
    static LAUNCHED: std::sync::LazyLock<Option<bool>> = std::sync::LazyLock::new(|| {
        in_view_in(crate::rt_gi::process_args())
    });
    crate::lab::toggle_bool("car_rt_maps_in_view", LAUNCHED.unwrap_or_else(crate::rt_reflect::mirror::active))
}

pub const SEALED_SWITCHES: [&str; 2] = ["--car-rt-maps-sealed", "--no-car-rt-maps-sealed"];

pub fn sealed_in(args: &[String]) -> bool {
    crate::facade::given_switch(args, SEALED_SWITCHES[0], SEALED_SWITCHES[1]).unwrap_or(false)
}

fn sealed_only() -> bool {
    static LAUNCHED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        sealed_in(crate::rt_gi::process_args())
    });
    crate::lab::toggle_bool("car_rt_maps_sealed", *LAUNCHED)
}

/// How far a car reaches past its body's sphere (m): an open door.
const DOOR_M: f32 = 1.5;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ProbeParams {
    /// x: how many maps to trace this frame
    counts: [u32; 4],
    /// slot -> agent
    agents: [[u32; 4]; (SLOTS / 4) as usize],
    /// the slots to trace, `counts.x` of them
    traced: [[u32; 4]; (SLOTS / 4) as usize],
}

/// The car of a slot, and the sphere round it (agents_cull.wgsl `ag_sphere`).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Near {
    agent: u32,
    centre: glam::Vec3,
    radius: f32,
    /// where it stands (world y)
    floor: f32,
}

impl Near {
    fn new(agent: u32, a: &GpuAgent, [x, y, z, radius]: [f32; 4]) -> Self {
        let centre = glam::Vec3::from(a.pos) + glam::Quat::from_array(a.rot) * (glam::Vec3::new(x, y, z) * a.scale);
        Self { agent, centre, radius: radius * a.scale.max(1.0) + DOOR_M, floor: a.pos[1] }
    }

    fn outside(&self, planes: &[glam::Vec4; 6]) -> bool {
        planes.iter().any(|p| p.truncate().dot(self.centre) + p.w < -self.radius)
    }
}

impl ProbeParams {
    /// The slots of `near`, and of them those to trace: all, or the ones in view; and none that
    /// stands above `roof`.
    fn new(near: &[Near], view: Option<&[glam::Vec4; 6]>, roof: Option<f32>) -> Self {
        let mut p = Self::zeroed();
        for (s, car) in near.iter().enumerate() {
            p.agents[s / 4][s % 4] = car.agent;
            if view.is_none_or(|planes| !car.outside(planes)) && roof.is_none_or(|y| car.floor <= y) {
                let n = p.counts[0] as usize;
                p.traced[n / 4][n % 4] = s as u32;
                p.counts[0] += 1;
            }
        }
        p
    }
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
    /// the body's sphere of each model that is a car (eo-agents `CLASS_VEHICLE`)
    vehicle: Vec<Option<[f32; 4]>>,
    /// how many maps this frame traces
    used: AtomicU32,
    rows: AtomicU32,
    eye: Mutex<glam::Vec3>,
    /// this frame's cars by slot
    near: Mutex<Vec<Near>>,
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
        // (`--true-sources`) cars alone: phones, bags and contact patches near the lens are rigid
        // bodies of the same class and took the cars' maps
        let cars_only = crate::true_sources::on();
        let vehicle = lib_models.iter()
            .map(|m| (if cars_only { m.is_road_vehicle() } else { m.class == eo_agents::CLASS_VEHICLE }).then(|| [m.center[0], m.center[1], m.center[2], m.radius]))
            .collect();
        CarProbes {
            params, slots, slots_view, hi_view, lo_view, bgl, bg, vehicle,
            used: AtomicU32::new(0), rows: AtomicU32::new(0), eye: Mutex::new(glam::Vec3::splat(f32::MAX)), near: Default::default(),
        }
    }

    /// This frame's camera: the next `assign` ranks the cars from here, and the maps of
    /// this frame's cars that it cannot see are left out. `roof` is the sealed view's cut
    /// (0: none).
    pub fn look_from(&self, queue: &wgpu::Queue, eye: glam::Vec3, view: &[glam::Vec4; 6], roof: f32) {
        *self.eye.lock().unwrap() = eye;
        let view = in_view_only().then_some(view);
        let roof = (roof != 0.0 && sealed_only()).then_some(roof);
        if view.is_some() || roof.is_some() {
            self.write(queue, view, roof);
        }
    }

    fn write(&self, queue: &wgpu::Queue, view: Option<&[glam::Vec4; 6]>, roof: Option<f32>) {
        let p = ProbeParams::new(&self.near.lock().unwrap(), view, roof);
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
        self.used.store(p.counts[0], Ordering::Relaxed);
    }

    /// With this frame's agents (`AgentsGpu::upload`, the same indices the draw reads): the
    /// nearest cars within the reach take a slot, the slot table says which, the rest none.
    pub fn assign(&self, queue: &wgpu::Queue, agents: &[GpuAgent]) {
        let eye = *self.eye.lock().unwrap();
        let mut near: Vec<(f32, u32)> = agents
            .iter()
            .enumerate()
            .filter(|(_, a)| a.scale > 0.0 && self.vehicle.get(a.model as usize).copied().flatten().is_some())
            .filter_map(|(i, a)| {
                let d2 = (glam::Vec3::from(a.pos) - eye).length_squared();
                (d2 <= RANGE_M * RANGE_M).then_some((d2, i as u32))
            })
            .collect();
        if near.len() > SLOTS as usize {
            near.select_nth_unstable_by(SLOTS as usize, |a, b| a.0.total_cmp(&b.0));
            near.truncate(SLOTS as usize);
        }
        *self.near.lock().unwrap() = near.iter().map(|&(_, i)| {
            let a = &agents[i as usize];
            Near::new(i, a, self.vehicle[a.model as usize].unwrap())
        }).collect();
        self.write(queue, None, None);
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Every car keeps its slot; only those the camera can see are traced.
    #[test]
    fn car_maps_in_view_leave_out_only_hidden_cars() {
        let cam = crate::camera::Camera::new(glam::Vec3::new(0., 1.6, 0.), 0., 0., 1.6);
        let planes = crate::camera::frustum_planes(cam.view_proj());
        let ahead = cam.view_proj().inverse().project_point3(glam::Vec3::new(0., 0., 0.5)) - cam.eye;
        let ahead = glam::Vec3::new(ahead.x, 0., ahead.z).normalize();
        let aside = ahead.cross(glam::Vec3::Y);
        let car = |at: glam::Vec3| GpuAgent { pos: at.to_array(), rot: [0., 0., 0., 1.], scale: 1., ..Default::default() };
        let near: Vec<_> = [ahead * 20., -ahead * 20., aside * 40., ahead * 8. + aside * 3., -ahead * 2.].iter().enumerate()
            .map(|(i, &at)| Near::new(10 + i as u32, &car(at), [0., 0.7, 0., 2.6])).collect();
        let all = ProbeParams::new(&near, None, None);
        assert_eq!((all.counts[0], all.traced[0], all.traced[1][0]), (5, [0, 1, 2, 3], 4));
        let seen = ProbeParams::new(&near, Some(&planes), None);
        assert_eq!(seen.agents, all.agents, "the slots stay");
        assert_eq!((seen.counts[0], &seen.traced[0][..3]), (3, &[0, 3, 4][..]), "a car round the eye is in view too");
        // No point of a body left out lies in the view.
        for (s, car) in near.iter().enumerate().filter(|(s, _)| !seen.traced[0][..3].contains(&(*s as u32))) {
            for k in 0..256 {
                let turn = glam::Quat::from_rotation_y(k as f32 * 0.7) * glam::Quat::from_rotation_x(k as f32 * 1.3);
                let point = car.centre + turn * glam::Vec3::Z * (car.radius - DOOR_M);
                assert!(planes.iter().any(|p| p.truncate().dot(point) + p.w < 0.), "slot {s} at {point}");
            }
        }
    }

    /// A car above the station's roof takes no ray from a sealed view; one below it does; the
    /// slots stay, so the frame the cut goes every car is traced again.
    #[test]
    fn car_maps_sealed_leave_out_the_street_above() {
        let car = |y: f32| Near::new(1, &GpuAgent { pos: [0., y, 10.], rot: [0., 0., 0., 1.], scale: 1., ..Default::default() }, [0., 0.7, 0., 2.6]);
        let near = [car(2.6), car(-14.8), car(-9.4), car(2.5)];
        let sealed = ProbeParams::new(&near, None, Some(-1.0));
        assert_eq!((sealed.counts[0], &sealed.traced[0][..2]), (2, &[1, 2][..]));
        let open = ProbeParams::new(&near, None, None);
        assert_eq!((open.counts[0], open.agents), (4, sealed.agents));
    }
}
