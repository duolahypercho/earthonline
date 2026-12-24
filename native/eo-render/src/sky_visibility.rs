//! `--one-light-cache` bit 128: how much of the sky a point sees, from geometry alone, in two
//! grids round the eye, for the light field's forward feed in place of the world probes.
//!
//! A cell casts `RAYS` rays over the upper hemisphere against the traced scene once and keeps
//! the share of the open sky's irradiance as `a0 + a . n` (sky_visibility.wgsl). No light, so
//! a filled cell stays right until the geometry round it changes (`changed`) or the grid
//! scrolls past it. This file chooses which cells are cast each frame: the coarse grid before
//! the fine one, in view before behind, nearest first, within a fixed budget. A cell not yet
//! cast takes the coarser grid's value; with neither, the screen's own visibility stands.
use glam::{IVec3, Vec3};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

#[cfg(test)]
mod tests;

/// Cell side (m), cells along x, y, z, and cells below the eye's cell.
#[derive(Clone, Copy)]
pub(crate) struct Level {
    pub cell: f32,
    pub dims: IVec3,
    pub below: i32,
}

/// 2 m out to 64 m, 8 m out to 256 m.
pub(crate) const LEVELS: [Level; 2] = [
    Level { cell: 2.0, dims: IVec3::new(64, 16, 64), below: 4 },
    Level { cell: 8.0, dims: IVec3::new(64, 8, 64), below: 2 },
];
pub(crate) const RAYS: u32 = 48;
/// Cells cast a frame.
pub(crate) const BUDGET: usize = 256;
/// And while coarse cells near the eye are missing (a launch, a jump).
pub(crate) const BURST: usize = 1024;
/// "Near the eye", in coarse cells.
const BURST_CELLS: i32 = 4;
/// How far past a changed box cells are cast again (m), by level: a ray reaches farther, but
/// a change far off takes a small share of a cell's sky.
const CHANGE_REACH: [f32; 2] = [16.0, 48.0];
/// An estimate of one ray's time (ns), for the status; not measured.
const RAY_NS: f32 = 12.0;
/// Bytes of the cells' buffer: two words a cell.
pub(crate) fn cell_bytes() -> u64 {
    LEVELS.iter().map(|l| (l.dims.x * l.dims.y * l.dims.z) as u64 * 8).sum()
}

/// A cell to cast.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Ask {
    pub level: u32,
    pub cell: IVec3,
}

struct Grid {
    /// The cell each slot holds, or none.
    held: Vec<Option<IVec3>>,
    origin: IVec3,
    /// Offsets from the window's origin, nearest to the eye's cell first.
    order: Vec<IVec3>,
}

/// Which cells are filled, and which next.
pub(crate) struct Schedule {
    grids: [Grid; 2],
    /// Cells of the windows not yet cast after the last plan.
    pub waiting: usize,
}

fn slot(l: &Level, c: IVec3) -> usize {
    let w = c.rem_euclid(l.dims);
    ((w.y * l.dims.z + w.z) * l.dims.x + w.x) as usize
}

impl Schedule {
    pub fn new() -> Self {
        let grid = |l: &Level| {
            let centre = IVec3::new(l.dims.x / 2, l.below, l.dims.z / 2);
            let mut order: Vec<IVec3> = (0..l.dims.y)
                .flat_map(|y| (0..l.dims.z).flat_map(move |z| (0..l.dims.x).map(move |x| IVec3::new(x, y, z))))
                .collect();
            order.sort_by_key(|&o| (o - centre).length_squared());
            Grid { held: vec![None; order.len()], origin: IVec3::ZERO, order }
        };
        Self { grids: LEVELS.map(|l| grid(&l)), waiting: 0 }
    }

    /// The windows' origins in cells.
    pub fn origins(&self) -> [IVec3; 2] {
        [self.grids[0].origin, self.grids[1].origin]
    }

    /// The cells to cast this frame with the eye at `eye` looking along `forward`.
    pub fn plan(&mut self, eye: Vec3, forward: Vec3) -> Vec<Ask> {
        for (g, l) in self.grids.iter_mut().zip(LEVELS) {
            g.origin = (eye / l.cell).floor().as_ivec3() - IVec3::new(l.dims.x / 2, l.below, l.dims.z / 2);
        }
        // a launch or a jump: the coarse cells round the eye at once
        let near = {
            let (g, l) = (&self.grids[1], LEVELS[1]);
            let centre = IVec3::new(l.dims.x / 2, l.below, l.dims.z / 2);
            g.order.iter().take_while(|&&o| (o - centre).abs().max_element() <= BURST_CELLS)
                .any(|&o| g.held[slot(&l, g.origin + o)] != Some(g.origin + o))
        };
        let budget = if near { BURST } else { BUDGET };
        let ahead = Vec3::new(forward.x, 0.0, forward.z).normalize_or_zero();
        let mut out = Vec::with_capacity(budget);
        let mut waiting = 0;
        for level in [1usize, 0] {
            let l = LEVELS[level];
            let g = &mut self.grids[level];
            let centre = IVec3::new(l.dims.x / 2, l.below, l.dims.z / 2);
            // round the eye first whichever way it looks, then ahead, then behind
            for tier in 0..3 {
                for k in 0..g.order.len() {
                    let o = g.order[k];
                    let d = (o - centre).as_vec3();
                    let flat = Vec3::new(d.x, 0.0, d.z);
                    let of = if (o - centre).abs().max_element() <= BURST_CELLS {
                        0
                    } else if flat.dot(ahead) >= -0.3 * flat.length() {
                        1
                    } else {
                        2
                    };
                    if of != tier {
                        continue;
                    }
                    let c = g.origin + o;
                    let s = slot(&l, c);
                    if g.held[s] == Some(c) {
                        continue;
                    }
                    if out.len() < budget {
                        g.held[s] = Some(c);
                        out.push(Ask { level: level as u32, cell: c });
                    } else {
                        waiting += 1;
                    }
                }
            }
        }
        self.waiting = waiting;
        out
    }

    /// The geometry in `min..=max` changed: the cells within reach of it are cast again.
    pub fn changed(&mut self, min: Vec3, max: Vec3) {
        if !(min.is_finite() && max.is_finite() && min.cmple(max).all()) {
            return;
        }
        for (level, (g, l)) in self.grids.iter_mut().zip(LEVELS).enumerate() {
            let lo = ((min - CHANGE_REACH[level]) / l.cell).floor().as_ivec3();
            let hi = ((max + CHANGE_REACH[level]) / l.cell).floor().as_ivec3();
            for held in g.held.iter_mut() {
                if held.is_some_and(|c| c.cmpge(lo).all() && c.cmple(hi).all()) {
                    *held = None;
                }
            }
        }
    }

    pub fn filled(&self) -> usize {
        self.grids.iter().map(|g| g.held.iter().filter(|h| h.is_some()).count()).sum()
    }
}

static CHANGES: Mutex<Vec<(Vec3, Vec3)>> = Mutex::new(Vec::new());
static FILLED: AtomicU32 = AtomicU32::new(0);
static WAITING: AtomicU32 = AtomicU32::new(0);
static CAST: AtomicU32 = AtomicU32::new(0);

/// Static geometry in the box came, went or was rebuilt (rt_scene.rs). Nothing without the
/// switch.
pub(crate) fn changed(min: Vec3, max: Vec3) {
    if crate::one_light_cache::launched() {
        let mut c = CHANGES.lock().unwrap_or_else(|e| e.into_inner());
        if c.len() < 4096 {
            c.push((min, max));
        }
    }
}

/// Whether the feed reads this volume this frame: bit 64 (no probes in the feed) and bit 128.
pub(crate) fn active() -> bool {
    let bits = crate::one_light_cache::bits();
    bits & (crate::one_light_cache::FEED | crate::one_light_cache::SKY) == (crate::one_light_cache::FEED | crate::one_light_cache::SKY)
}

/// Cells filled and waiting, those cast in the last frame and an estimate of their time;
/// `null` without the switch.
pub fn status() -> serde_json::Value {
    if !crate::one_light_cache::launched() {
        return serde_json::Value::Null;
    }
    let cast = CAST.load(Ordering::Relaxed);
    serde_json::json!({
        "filled": FILLED.load(Ordering::Relaxed),
        "waiting": WAITING.load(Ordering::Relaxed),
        "cast_last_frame": cast,
        "microseconds_estimated": (cast as f32 * RAYS as f32 * RAY_NS / 1000.0).round(),
        "bytes": cell_bytes(),
    })
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniform {
    /// xyz a window's origin in cells, w the cells to cast this frame (level 0's row).
    origin: [[i32; 4]; 2],
}

/// The fill pass's text: the traced scene and sky_visibility.wgsl.
pub(crate) fn fill_source() -> String {
    let text = crate::wgsl!("sky_visibility.wgsl");
    let (common, fill) = text.split_once("// sv:fill\n").expect("sky_visibility.wgsl parts");
    let fill = fill.split_once("// sv:read\n").expect("sky_visibility.wgsl parts").0;
    crate::rt_scene::module_source(&format!("{common}{fill}"))
}

/// What a reader of the volume adds to its module: the cells at group 2.
pub(crate) fn read_source() -> String {
    let text = crate::wgsl!("sky_visibility.wgsl");
    let common = text.split_once("// sv:fill\n").expect("sky_visibility.wgsl parts").0;
    format!("{common}{}", text.split_once("// sv:read\n").expect("sky_visibility.wgsl parts").1)
}

/// The volume on the card.
pub(crate) struct SkyVisibility {
    schedule: Mutex<Schedule>,
    uniform: wgpu::Buffer,
    asks: wgpu::Buffer,
    fill: wgpu::ComputePipeline,
    fill_bind: wgpu::BindGroup,
    pub read_layout: wgpu::BindGroupLayout,
    pub read_bind: wgpu::BindGroup,
}

impl SkyVisibility {
    pub fn new(d: &wgpu::Device, scene: &wgpu::BindGroupLayout) -> Self {
        use wgpu::BufferUsages as U;
        let buffer = |label, size, usage| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        let uniform = buffer("sky-visibility", size_of::<Uniform>() as u64, U::UNIFORM | U::COPY_DST);
        let cells = buffer("sky-visibility-cells", cell_bytes(), U::STORAGE | U::COPY_SRC);
        let asks = buffer("sky-visibility-asks", (BURST * 16) as u64, U::STORAGE | U::COPY_DST);
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding, visibility: wgpu::ShaderStages::COMPUTE, count: None,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        };
        let held = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("sky-visibility"), entries });
        let fill_layout = layout(&[entry(0, wgpu::BufferBindingType::Uniform), entry(1, held(false)), entry(2, held(true))]);
        let read_layout = layout(&[entry(0, wgpu::BufferBindingType::Uniform), entry(3, held(true))]);
        let group = |layout, entries: &[(u32, &wgpu::Buffer)]| {
            let entries: Vec<_> = entries.iter().map(|&(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }).collect();
            d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("sky-visibility"), layout, entries: &entries })
        };
        let fill_bind = group(&fill_layout, &[(0, &uniform), (1, &cells), (2, &asks)]);
        let read_bind = group(&read_layout, &[(0, &uniform), (3, &cells)]);
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("sky_visibility.wgsl"), source: wgpu::ShaderSource::Wgsl(fill_source().into()) });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("sky-visibility"), bind_group_layouts: &[Some(scene), Some(&fill_layout)], immediate_size: 0 });
        let fill = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("sky-visibility-fill"), layout: Some(&pl), module: &module, entry_point: Some("sv_fill"), compilation_options: Default::default(), cache: None });
        Self { schedule: Mutex::new(Schedule::new()), uniform, asks, fill, fill_bind, read_layout, read_bind }
    }

    /// Casts this frame's cells. Encode before the pass that reads them.
    pub fn encode(&self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, scene: &wgpu::BindGroup, eye: Vec3, forward: Vec3) {
        let mut schedule = self.schedule.lock().unwrap_or_else(|e| e.into_inner());
        for (min, max) in std::mem::take(&mut *CHANGES.lock().unwrap_or_else(|e| e.into_inner())) {
            schedule.changed(min, max);
        }
        let asks = schedule.plan(eye, forward);
        let [a, b] = schedule.origins();
        let u = Uniform { origin: [[a.x, a.y, a.z, asks.len() as i32], [b.x, b.y, b.z, 0]] };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        FILLED.store(schedule.filled() as u32, Ordering::Relaxed);
        WAITING.store(schedule.waiting as u32, Ordering::Relaxed);
        CAST.store(asks.len() as u32, Ordering::Relaxed);
        if asks.is_empty() {
            return;
        }
        let words: Vec<[i32; 4]> = asks.iter().map(|a| [a.cell.x, a.cell.y, a.cell.z, a.level as i32]).collect();
        queue.write_buffer(&self.asks, 0, bytemuck::cast_slice(&words));
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sky-visibility"), timestamp_writes: None });
        pass.set_pipeline(&self.fill);
        pass.set_bind_group(0, scene, &[]);
        pass.set_bind_group(1, &self.fill_bind, &[]);
        pass.dispatch_workgroups((asks.len() as u32).div_ceil(16), 1, 1);
    }
}
