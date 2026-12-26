//! `--one-light-cache` bit 128: the light at a point, in two grids round the eye, for the light
//! field's forward feed in place of the world probes.
//!
//! A cell casts `RAYS` rays over the sphere against the traced scene and keeps the irradiance
//! along six axes (sky_visibility.wgsl): each hit's light from the hit cache's cell there, the
//! sun on a hit no cell holds, the sky on a miss, so a room without sky has the room's light.
//! This file chooses which cells are cast each frame: the coarse grid before the fine one, in
//! view before behind, nearest first, within a fixed budget; and, the cells' light changing
//! with the hour and as the hit cache learns, `REFRESH` filled cells a frame in turn. A cell
//! not yet cast takes the coarser grid's value; with neither, the screen's own stands.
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
pub(crate) const RAYS: u32 = 128;
/// Filled cells cast again a frame.
pub(crate) const REFRESH: usize = 64;
/// Words of a cell: nine of irradiance and its tag.
const CELL_BYTES: u64 = 40;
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
/// More changed boxes than this in a frame are joined by the square of this side (m).
const JOIN_OVER: usize = 32;
const JOIN_M: f32 = 64.0;
/// Bytes of the cells' buffer.
pub(crate) fn cell_bytes() -> u64 {
    LEVELS.iter().map(|l| (l.dims.x * l.dims.y * l.dims.z) as u64 * CELL_BYTES).sum()
}

/// A cell to cast.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Ask {
    pub level: u32,
    pub cell: IVec3,
}

struct Grid {
    /// The cell each slot holds, or none; after a plan, only cells of the window.
    held: Vec<Option<IVec3>>,
    origin: IVec3,
    /// Offsets from the window's origin, nearest to the eye's cell first.
    order: Vec<IVec3>,
    /// Each offset's place in `order`, by the offset's linear index.
    rank: Vec<u32>,
    /// The cells not yet cast, as places in `order`, rising: those round the eye, and the rest.
    near: Vec<u32>,
    far: Vec<u32>,
    /// `near` and `far` are those of `origin`.
    listed: bool,
}

/// Which cells are filled, and which next.
pub(crate) struct Schedule {
    grids: [Grid; 2],
    /// The leading cells of the coarse order that are round the eye: one of them missing
    /// asks for a burst.
    burst_prefix: u32,
    /// Cells of the windows not yet cast.
    pub waiting: usize,
    /// The next cell to look at again: the fine grid's order, then the coarse one's.
    turn: usize,
    /// Cells looked at so far (for the tests: a frame at rest looks at none).
    pub touched: usize,
}

fn slot(l: &Level, c: IVec3) -> usize {
    let w = c.rem_euclid(l.dims);
    ((w.y * l.dims.z + w.z) * l.dims.x + w.x) as usize
}

fn centre(l: &Level) -> IVec3 {
    IVec3::new(l.dims.x / 2, l.below, l.dims.z / 2)
}

fn round_the_eye(l: &Level, o: IVec3) -> bool {
    (o - centre(l)).abs().max_element() <= BURST_CELLS
}

impl Grid {
    fn new(l: &Level) -> Self {
        let centre = centre(l);
        let mut order: Vec<IVec3> = (0..l.dims.y)
            .flat_map(|y| (0..l.dims.z).flat_map(move |z| (0..l.dims.x).map(move |x| IVec3::new(x, y, z))))
            .collect();
        order.sort_by_key(|&o| (o - centre).length_squared());
        let mut rank = vec![0; order.len()];
        for (k, o) in order.iter().enumerate() {
            rank[((o.y * l.dims.z + o.z) * l.dims.x + o.x) as usize] = k as u32;
        }
        Grid { held: vec![None; order.len()], origin: IVec3::ZERO, order, rank, near: Vec::new(), far: Vec::new(), listed: false }
    }

    /// The missing cells of the window at `origin`, after it moved. A slot that held a cell
    /// now outside is emptied: a change out there would not be seen.
    fn list(&mut self, l: &Level) {
        self.near.clear();
        self.far.clear();
        for (k, &o) in self.order.iter().enumerate() {
            let c = self.origin + o;
            let s = slot(l, c);
            if self.held[s] == Some(c) {
                continue;
            }
            self.held[s] = None;
            if round_the_eye(l, o) { &mut self.near } else { &mut self.far }.push(k as u32);
        }
        self.listed = true;
    }

    /// Casts the missing cells in turn, at most up to `budget` in `out`: round the eye first
    /// whichever way it looks, then ahead, then behind.
    fn take(&mut self, level: u32, ahead: Vec3, budget: usize, out: &mut Vec<Ask>, touched: &mut usize) {
        let l = LEVELS[level as usize];
        let cast = |k: u32, held: &mut [Option<IVec3>], out: &mut Vec<Ask>| {
            let c = self.origin + self.order[k as usize];
            held[slot(&l, c)] = Some(c);
            out.push(Ask { level, cell: c });
        };
        let n = self.near.len().min(budget - out.len());
        *touched += n;
        for k in self.near.drain(..n) {
            cast(k, &mut self.held, out);
        }
        // those ahead; `kept` of the first `seen` stay, the ones behind
        let (mut kept, mut seen) = (0, 0);
        while seen < self.far.len() && out.len() < budget {
            let k = self.far[seen];
            seen += 1;
            let d = (self.order[k as usize] - centre(&l)).as_vec3();
            let flat = Vec3::new(d.x, 0.0, d.z);
            if flat.dot(ahead) >= -0.3 * flat.length() {
                cast(k, &mut self.held, out);
            } else {
                self.far[kept] = k;
                kept += 1;
            }
        }
        *touched += seen;
        self.far.drain(kept..seen);
        // all that is left now lies behind
        let n = self.far.len().min(budget - out.len());
        *touched += n;
        for k in self.far.drain(..n) {
            cast(k, &mut self.held, out);
        }
    }

    /// Empties the window's cells in `lo..=hi`.
    fn forget(&mut self, l: &Level, lo: IVec3, hi: IVec3, touched: &mut usize) {
        // a window that has moved since it was listed is listed anew by the next plan
        let lo = lo.max(self.origin);
        let hi = hi.min(self.origin + l.dims - IVec3::ONE);
        if !self.listed || lo.cmpgt(hi).any() {
            return;
        }
        let (near, far) = (self.near.len(), self.far.len());
        for y in lo.y..=hi.y {
            for z in lo.z..=hi.z {
                for x in lo.x..=hi.x {
                    let c = IVec3::new(x, y, z);
                    let s = slot(l, c);
                    *touched += 1;
                    if self.held[s] != Some(c) {
                        continue;
                    }
                    self.held[s] = None;
                    let o = c - self.origin;
                    let k = self.rank[((o.y * l.dims.z + o.z) * l.dims.x + o.x) as usize];
                    if round_the_eye(l, o) { &mut self.near } else { &mut self.far }.push(k);
                }
            }
        }
        if self.near.len() > near {
            self.near.sort_unstable();
        }
        if self.far.len() > far {
            self.far.sort_unstable();
        }
    }
}

impl Schedule {
    pub fn new() -> Self {
        let grids = LEVELS.map(|l| Grid::new(&l));
        let burst_prefix = grids[1].order.iter().take_while(|&&o| round_the_eye(&LEVELS[1], o)).count() as u32;
        Self { grids, burst_prefix, waiting: 0, turn: 0, touched: 0 }
    }

    /// The windows' origins in cells.
    pub fn origins(&self) -> [IVec3; 2] {
        [self.grids[0].origin, self.grids[1].origin]
    }

    /// The cells to cast this frame with the eye at `eye` looking along `forward`.
    pub fn plan(&mut self, eye: Vec3, forward: Vec3) -> Vec<Ask> {
        for (g, l) in self.grids.iter_mut().zip(LEVELS) {
            let origin = (eye / l.cell).floor().as_ivec3() - centre(&l);
            if g.listed && g.origin == origin {
                continue;
            }
            g.origin = origin;
            g.list(&l);
            self.touched += g.order.len();
        }
        self.waiting = self.grids.iter().map(|g| g.near.len() + g.far.len()).sum();
        if self.waiting == 0 {
            return Vec::new();
        }
        // a launch or a jump: the coarse cells round the eye at once
        let near = self.grids[1].near.first().is_some_and(|&k| k < self.burst_prefix);
        let budget = if near { BURST } else { BUDGET };
        let ahead = Vec3::new(forward.x, 0.0, forward.z).normalize_or_zero();
        let mut out = Vec::with_capacity(budget.min(self.waiting));
        for level in [1usize, 0] {
            self.grids[level].take(level as u32, ahead, budget, &mut out, &mut self.touched);
        }
        self.waiting -= out.len();
        out
    }

    /// Adds to `out` the next `n` cells that are filled, to cast again; looks at `n` places.
    pub fn refresh(&mut self, n: usize, out: &mut Vec<Ask>) {
        let fine = self.grids[0].order.len();
        let all = fine + self.grids[1].order.len();
        for _ in 0..n {
            let (level, k) = if self.turn < fine { (0, self.turn) } else { (1, self.turn - fine) };
            self.turn = (self.turn + 1) % all;
            let g = &self.grids[level];
            let cell = g.origin + g.order[k];
            let ask = Ask { level: level as u32, cell };
            // (one cast this frame already is not cast twice)
            if g.held[slot(&LEVELS[level], cell)] == Some(cell) && !out.contains(&ask) {
                out.push(ask);
            }
        }
    }

    /// The geometry in these boxes changed: the cells within reach of them are cast again.
    /// Many boxes (a district streaming in) are first joined by the `JOIN_M` square their
    /// middle lies in, so no cell is walked once for every box.
    pub fn changed(&mut self, boxes: &[(Vec3, Vec3)]) {
        let sound = boxes.iter().copied().filter(|(min, max)| min.is_finite() && max.is_finite() && min.cmple(*max).all());
        let boxes: Vec<(Vec3, Vec3)> = if boxes.len() <= JOIN_OVER {
            sound.collect()
        } else {
            let mut squares = std::collections::HashMap::<(i32, i32), (Vec3, Vec3)>::new();
            for (min, max) in sound {
                let m = (min + max) * 0.5 / JOIN_M;
                let held = squares.entry((m.x.floor() as i32, m.z.floor() as i32)).or_insert((min, max));
                *held = (held.0.min(min), held.1.max(max));
            }
            squares.into_values().collect()
        };
        for (level, (g, l)) in self.grids.iter_mut().zip(LEVELS).enumerate() {
            for &(min, max) in &boxes {
                let lo = ((min - CHANGE_REACH[level]) / l.cell).floor().as_ivec3();
                let hi = ((max + CHANGE_REACH[level]) / l.cell).floor().as_ivec3();
                g.forget(&l, lo, hi, &mut self.touched);
            }
        }
        self.waiting = self.grids.iter().map(|g| g.near.len() + g.far.len()).sum();
    }

    pub fn filled(&self) -> usize {
        let cells: usize = self.grids.iter().map(|g| if g.listed { g.order.len() } else { 0 }).sum();
        cells - self.grids.iter().map(|g| g.near.len() + g.far.len()).sum::<usize>()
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
        } else if let Some(last) = c.last_mut() {
            // full: the last box grows rather than a change be lost
            *last = (last.0.min(min), last.1.max(max));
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
    eye: [f32; 4],
}

/// The fill pass's text: the traced scene, the hit cache's cells as a module outside the
/// gather reads them, and sky_visibility.wgsl.
pub(crate) fn fill_source() -> String {
    let text = crate::wgsl!("sky_visibility.wgsl");
    let (common, fill) = text.split_once("// sv:fill\n").expect("sky_visibility.wgsl parts");
    let fill = fill.split_once("// sv:read\n").expect("sky_visibility.wgsl parts").0;
    let fill = if crate::lumen_haze::launched() { with_walls(fill) } else { fill.to_owned() };
    let mut s = crate::rt_scene::module_source(&format!("{common}{fill}"));
    crate::rt_gi::lumen::hit_cache::hits_read_cells(&mut s, "sv.eye.xyz");
    s
}

/// The directions of a cell's wall table (walls.wgsl SV_WALL_TEXELS).
pub(crate) const WALL_TEXELS: u64 = 100;

/// Bytes of the wall table's buffer, which only `--lumen-haze` has.
pub(crate) fn wall_bytes() -> u64 {
    cell_bytes() / CELL_BYTES * WALL_TEXELS * 4
}

/// What a module that writes or reads the wall table starts with.
pub(crate) fn walls_source() -> &'static str {
    crate::wgsl!("sky_visibility/walls.wgsl").split_once("// sv:walls-fill\n").expect("walls.wgsl parts").0
}

/// The fill's part of sky_visibility.wgsl with each cell's wall table written too.
fn with_walls(fill: &str) -> String {
    let writes = crate::wgsl!("sky_visibility/walls.wgsl").split_once("// sv:walls-fill\n").expect("walls.wgsl parts").1;
    let mut s = format!("{}{writes}{fill}", walls_source());
    for (at, to) in [
        // a ray's plane: people, cars and panes are passed here as for the light
        (
            "    if (!h.hit || (h.flags & RT_HF_WATER) != 0u) {\n",
            "    sv_note(h.hit && (h.flags & (RT_HF_WATER | RT_HF_PERSON | RT_HF_CAR_PAINT | RT_F_GLASS)) == 0u, h.n, d, h.t);\n    if (!h.hit || (h.flags & RT_HF_WATER) != 0u) {\n",
        ),
        (
            "    sv_ray[lane] = sv_light(p, sv_dir(lane), lane);\n    workgroupBarrier();\n",
            "    sv_ray[lane] = sv_light(p, sv_dir(lane), lane);\n    sv_planes[lane] = sv_hit_plane;\n    workgroupBarrier();\n    sv_wall_texel(lane, sv_slot(level, ask.xyz));\n",
        ),
    ] {
        assert_eq!(s.matches(at).count(), 1, "--lumen-haze: {at}");
        s = s.replace(at, to);
    }
    s
}

/// What a reader of the volume adds to its module: the cells at group 2.
pub(crate) fn read_source() -> String {
    let text = crate::wgsl!("sky_visibility.wgsl");
    let common = text.split_once("// sv:fill\n").expect("sky_visibility.wgsl parts").0;
    format!("{common}{}", text.split_once("// sv:read\n").expect("sky_visibility.wgsl parts").1)
}

/// The hit cache's buffers the fill's group binds. The traced passes are built anew when a
/// setting or a shader changes, with a new cache.
type Cells = (wgpu::Buffer, wgpu::Buffer);

/// The volume on the card.
pub(crate) struct SkyVisibility {
    schedule: Mutex<Schedule>,
    uniform: wgpu::Buffer,
    asks: wgpu::Buffer,
    cells: wgpu::Buffer,
    fill: wgpu::ComputePipeline,
    fill_layout: wgpu::BindGroupLayout,
    fill_bind: Mutex<Option<(Cells, wgpu::BindGroup)>>,
    pub read_layout: wgpu::BindGroupLayout,
    pub read_bind: wgpu::BindGroup,
    /// (`--lumen-haze`) The cells' wall tables; none without the switch.
    pub walls: Option<Walls>,
}

/// The wall tables, and what the haze binds in place of `read_bind`: the same and the tables.
pub(crate) struct Walls {
    buffer: wgpu::Buffer,
    pub layout: wgpu::BindGroupLayout,
    pub bind: wgpu::BindGroup,
}

impl SkyVisibility {
    pub fn new(d: &wgpu::Device, scene: &wgpu::BindGroupLayout) -> Self {
        use wgpu::BufferUsages as U;
        let buffer = |label, size, usage| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        let uniform = buffer("sky-visibility", size_of::<Uniform>() as u64, U::UNIFORM | U::COPY_DST);
        let cells = buffer("sky-visibility-cells", cell_bytes(), U::STORAGE | U::COPY_SRC);
        let asks = buffer("sky-visibility-asks", ((BURST + REFRESH) * 16) as u64, U::STORAGE | U::COPY_DST);
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding, visibility: wgpu::ShaderStages::COMPUTE, count: None,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        };
        let held = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("sky-visibility"), entries });
        let mut entries = vec![entry(0, wgpu::BufferBindingType::Uniform), entry(1, held(false)), entry(2, held(true))];
        entries.extend([31, 32].map(crate::rt_gi::lumen::hit_cache::lookup_entry));
        let launched = crate::lumen_haze::launched();
        if launched {
            entries.push(entry(4, held(false)));
        }
        let fill_layout = layout(&entries);
        let read_layout = layout(&[entry(0, wgpu::BufferBindingType::Uniform), entry(3, held(true))]);
        let read_bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky-visibility"), layout: &read_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: cells.as_entire_binding() },
            ],
        });
        let walls = launched.then(|| {
            let table = buffer("sky-visibility-walls", wall_bytes(), U::STORAGE);
            let haze = layout(&[entry(0, wgpu::BufferBindingType::Uniform), entry(3, held(true)), entry(4, held(true))]);
            let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("sky-visibility-walls"), layout: &haze,
                entries: &[(0, &uniform), (3, &cells), (4, &table)].map(|(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }),
            });
            Walls { buffer: table, layout: haze, bind }
        });
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("sky_visibility.wgsl"), source: wgpu::ShaderSource::Wgsl(fill_source().into()) });
        // group 2 is where the cells' text has its bindings
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("sky-visibility"), bind_group_layouts: &[Some(scene), None, Some(&fill_layout)], immediate_size: 0 });
        let fill = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("sky-visibility-fill"), layout: Some(&pl), module: &module, entry_point: Some("sv_fill"), compilation_options: Default::default(), cache: None });
        Self { schedule: Mutex::new(Schedule::new()), uniform, asks, cells, fill, fill_layout, fill_bind: Mutex::new(None), read_layout, read_bind, walls }
    }

    /// Casts this frame's cells with the light of the hit cache's `lookup` cells and names.
    /// Encode before the pass that reads them.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(&self, d: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, scene: &wgpu::BindGroup, lookup: (&wgpu::Buffer, &wgpu::Buffer), eye: Vec3, forward: Vec3) {
        let mut schedule = self.schedule.lock().unwrap_or_else(|e| e.into_inner());
        let changes = std::mem::take(&mut *CHANGES.lock().unwrap_or_else(|e| e.into_inner()));
        if !changes.is_empty() {
            schedule.changed(&changes);
        }
        let mut asks = schedule.plan(eye, forward);
        schedule.refresh(REFRESH, &mut asks);
        let [a, b] = schedule.origins();
        let u = Uniform { origin: [[a.x, a.y, a.z, asks.len() as i32], [b.x, b.y, b.z, 0]], eye: eye.extend(0.0).to_array() };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        FILLED.store(schedule.filled() as u32, Ordering::Relaxed);
        WAITING.store(schedule.waiting as u32, Ordering::Relaxed);
        CAST.store(asks.len() as u32, Ordering::Relaxed);
        if asks.is_empty() {
            return;
        }
        let words: Vec<[i32; 4]> = asks.iter().map(|a| [a.cell.x, a.cell.y, a.cell.z, a.level as i32]).collect();
        queue.write_buffer(&self.asks, 0, bytemuck::cast_slice(&words));
        let held: Cells = (lookup.0.clone(), lookup.1.clone());
        let mut bound = self.fill_bind.lock().unwrap_or_else(|e| e.into_inner());
        if bound.as_ref().is_none_or(|(k, _)| *k != held) {
            let entries: Vec<_> = [(0, &self.uniform), (1, &self.cells), (2, &self.asks), (31, lookup.0), (32, lookup.1)]
                .into_iter()
                .chain(self.walls.as_ref().map(|w| (4, &w.buffer)))
                .map(|(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() })
                .collect();
            let group = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("sky-visibility"), layout: &self.fill_layout, entries: &entries });
            *bound = Some((held, group));
        }
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("sky-visibility"), timestamp_writes: crate::pass_stamps::stamp("sky-visibility").compute() });
        pass.set_pipeline(&self.fill);
        pass.set_bind_group(0, scene, &[]);
        pass.set_bind_group(2, &bound.as_ref().expect("bound above").1, &[]);
        // one group a cell, a thread a ray
        pass.dispatch_workgroups(asks.len() as u32, 1, 1);
    }
}
