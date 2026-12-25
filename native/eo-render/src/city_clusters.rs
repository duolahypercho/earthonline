//! `--city-clusters`: the kit's walls, the streets and the landmarks drawn by
//! cluster in the faces pass of `--city-bins`, with exact triangles (no detail
//! choice). The lab toggle `city_clusters`: 0 off, 1 (with the switch) the
//! kit's walls, 2 the streets too, 3 the landmarks, structures and skirts too.
//! The records of what the city loads with are made then (the streets' far
//! strips, the landmarks), a tile's near pack's on the street worker.
//!
//! The kit worker cuts each building's opaque draw into clusters of at most
//! 128 triangles, in the draw's own order, and boxes them. A frame culls the
//! clusters of the drawn objects (frustum and depth pyramid; `city_clusters.wgsl`),
//! hides those objects' draw commands, and draws the clusters that are left, in
//! the order of the commands, with vertices pulled from the city's buffers. It
//! writes the same (object + 1, triangle of the draw) as the object path, so the
//! bins and every later pass are unchanged.
//!
//! Left to the lists: objects without records (other kinds, street paint, glass,
//! what the cluster route of `--nanite-city` rewrote), a material with holes, and every
//! frame in which the bins do not run. A cluster with a door's vertex is never
//! culled.
//!
//! `--cluster-models` adds a second table for the scene's model objects, whose
//! clusters have vertex lists of their own (`indexed.rs`).
use crate::city_counts::Ring;
use crate::kit::{PackArrival, RangeAlloc};
use crate::{GpuMaterial, GpuObject, Vertex};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use wgpu::{BufferUsages as Usage, ShaderStages};

pub(crate) mod indexed;

#[cfg(test)]
mod gpu_tests;
#[cfg(test)]
mod indexed_tests;
#[cfg(test)]
mod tests;

pub const SWITCHES: [&str; 4] = ["--city-clusters", "--no-city-clusters", "--cluster-models", "--no-cluster-models"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn cell() -> &'static AtomicBool {
    static ON: OnceLock<AtomicBool> = OnceLock::new();
    ON.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        AtomicBool::new(crate::facade::last_switch(&args, "--city-clusters", "--no-city-clusters"))
    })
}

fn models_cell() -> &'static AtomicBool {
    static ON: OnceLock<AtomicBool> = OnceLock::new();
    ON.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        AtomicBool::new(crate::facade::last_switch(&args, "--cluster-models", "--no-cluster-models"))
    })
}

/// Whether renderers made from now on have the models' clusters.
pub fn models_on() -> bool {
    models_cell().load(Ordering::Relaxed)
}

/// Overrides the command line, for tests.
pub fn set_models_on(on: bool) {
    models_cell().store(on, Ordering::Relaxed);
}

/// Candidates a phase at most (the shader's `LIMIT`): `CAP`, or what a test set.
static LIMIT: AtomicU32 = AtomicU32::new(CAP);

#[cfg(test)]
pub(crate) fn set_limit(n: u32) {
    LIMIT.store(n, Ordering::Relaxed);
}

/// Whether renderers and kit packs made from now on have clusters.
pub fn on() -> bool {
    cell().load(Ordering::Relaxed)
}

/// Overrides the command line, for tests.
pub fn set_on(on: bool) {
    cell().store(on, Ordering::Relaxed);
}

/// Triangles in a cluster (`city_clusters.wgsl`; 384 corners a draw instance).
pub(crate) const CHUNK: u32 = 128;
/// Candidates and commands a frame at most (the shaders' `CAP`).
pub(crate) const CAP: u32 = 1 << 17;
/// Records a table holds: every resident clustered draw's. A draw past them
/// keeps to its list, and the status counts it (`table_full_objects`).
pub(crate) const TABLE: u32 = 1 << 20;
/// `Entry::records`' top two bits: the step the object is clustered from, less one.
const STEP_SHIFT: u32 = 30;
/// The last step of the lab's `city_clusters`.
const STEPS: usize = 3;
/// Lists a phase, early and late together (`GROUPS`).
const GROUPS: usize = 14;
/// Words of a prefix-sum buffer: the data, the sums of 64, of 4096, the total.
const SCAN_WORDS: u64 = CAP as u64 + CAP as u64 / 64 + CAP as u64 / 4096 + 1;
/// Words of a phase's `args`: a draw for each group, then its counts.
const ARGS_WORDS: u64 = GROUPS as u64 * 4 + 4;

/// A cluster: its box, in the metres of its vertices, and its triangles. Only
/// `cl_first` and `cl_count` (city_clusters.wgsl) read `span`, and only
/// `cc_vertex` (faces.wgsl) turns a corner into a vertex: a cluster with a
/// vertex list and 8-bit indices of its own changes those and this word.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Record {
    pub lo: [f32; 3],
    /// 1: the game moves some of its vertices (a door's leaf).
    pub moves: u32,
    pub hi: [f32; 3],
    /// the first triangle in the draw, times 128, plus the triangles less one
    pub span: u32,
}

/// One building's opaque draw, cut into clusters: indices `first .. first +
/// count` of its pack, cluster `k` the triangles from `128 k`.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Range {
    pub first: u32,
    pub count: u32,
    /// A bit for each palette entry its vertices name.
    pub palette: [u64; 4],
    pub records: Vec<Record>,
}

/// Kit worker: the clusters of a pack as it will be uploaded.
pub(crate) fn cook(a: &PackArrival) -> Vec<Range> {
    let size = size_of::<Vertex>();
    let vertex = |i: usize| -> Option<Vertex> {
        a.vbytes.get(i * size..(i + 1) * size).map(bytemuck::pod_read_unaligned)
    };
    let index = |i: usize| -> Option<u32> { a.ibytes.get(4 * i..4 * i + 4).map(bytemuck::pod_read_unaligned) };
    let mut out = Vec::with_capacity(a.pack.buildings.len());
    'building: for (bi, b) in a.pack.buildings.iter().enumerate() {
        // The object `KitRuntime::make_job` makes of the walls: without the
        // see-through panes at the end, without the glass split off them. Should
        // it make another, no object matches the range and the lists draw it.
        let glass = a.opaque_glass_counts.get(bi).copied().unwrap_or(0);
        let count = b.index_count.saturating_sub(b.tier_a_index_count).saturating_sub(glass);
        if count < 3 || count % 3 != 0 {
            continue;
        }
        let door = b.door_first..b.door_first + b.door_count;
        let mut range = Range { first: b.index_start, count, ..Default::default() };
        let records = records(count, |corner| {
            let local = index((b.index_start + corner) as usize)?;
            let v = vertex((b.vertex_start + local) as usize)?;
            let entry = (v.color >> 24) as usize;
            range.palette[entry / 64] |= 1 << (entry % 64);
            Some((v.pos, door.contains(&local)))
        });
        let Some(records) = records else { continue 'building };
        range.records = records;
        out.push(range);
    }
    out
}

/// The records of a draw of `count` indices, `corner` giving each one's place
/// and whether the game moves it; `None` if a corner is missing.
fn records(count: u32, mut corner: impl FnMut(u32) -> Option<([f32; 3], bool)>) -> Option<Vec<Record>> {
    (0..count / 3)
        .step_by(CHUNK as usize)
        .map(|first| {
            let end = (first + CHUNK).min(count / 3);
            let mut record = Record { lo: [f32::INFINITY; 3], hi: [f32::NEG_INFINITY; 3], moves: 0, span: first * CHUNK + (end - first - 1) };
            for c in 3 * first..3 * end {
                let (pos, moves) = corner(c)?;
                for k in 0..3 {
                    record.lo[k] = record.lo[k].min(pos[k]);
                    record.hi[k] = record.hi[k].max(pos[k]);
                }
                record.moves |= u32::from(moves);
            }
            Some(record)
        })
        .collect()
}

/// The clusters of a draw with one material over `vertices`: its indices, each
/// counted from the draw's base vertex. A street tile's worker makes its near
/// pack's this way; the city's static draws do at load.
pub(crate) fn cook_draw(kind: u32, vertices: &[Vertex], indices: &[u32]) -> Option<Range> {
    let count = indices.len() as u32;
    if count < 3 || count % 3 != 0 {
        return None;
    }
    let records = records(count, |c| {
        let v = vertices.get(indices[c as usize] as usize)?;
        Some((v.pos, crate::cluster_geometry::submission::moves_in_shader(kind, v)))
    })?;
    // (the palette's first entry: the object's own material)
    Some(Range { first: 0, count, palette: [1, 0, 0, 0], records })
}

/// The step from which a static object is drawn by cluster, if it can be: a
/// draw of one material that the shader does not move, but for an escalator's
/// steps (`moves_in_shader`). Terrain stays in the lists: its grids share their
/// vertices, and a cluster pulls each corner by itself.
fn static_step(o: &GpuObject) -> Option<u32> {
    use crate::scene::ObjectKind as K;
    let kind = o.object_kind();
    if o.kind & crate::scene::BLEND_BIT != 0 {
        None
    } else if kind == K::Street as u32 {
        Some(2)
    } else {
        [K::Landmark, K::LandmarkNoShadow, K::StructureDeck, K::Structure, K::Skirt].iter().any(|&k| kind == k as u32).then_some(3)
    }
}

/// A cooked range with the object that draws it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Placed {
    pub object: u32,
    /// The object's first index in the city's index buffer.
    pub first_index: u32,
    pub range: Range,
    /// The step of the lab's `city_clusters` it is clustered from: 1 a kit
    /// wall, else `static_step`.
    pub step: u32,
}

/// The ranges of a pack that one of its `objects` draws whole. `index_base` is
/// the pack's place in the index buffer, `object_base` its first object.
pub(crate) fn place(ranges: Vec<Range>, objects: &[GpuObject], index_base: u32, object_base: u32) -> Vec<Placed> {
    let mut by: HashMap<(u32, u32), Range> = ranges.into_iter().map(|r| ((r.first, r.count), r)).collect();
    objects
        .iter()
        .zip(object_base..)
        .filter(|(o, _)| o.kind == crate::scene::ObjectKind::Kit as u32 && !crate::kit::is_glass_part(o))
        .filter_map(|(o, object)| {
            let range = by.remove(&(o.first_index.checked_sub(index_base)?, o.index_count))?;
            Some(Placed { object, first_index: o.first_index, range, step: 1 })
        })
        .collect()
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Entry {
    first_record: u32,
    records: u32,
    first_index: u32,
    index_count: u32,
}

/// `Phase` of the shader.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Phase {
    /// base, counter word, first command number, bound
    groups: [[u32; 4]; GROUPS],
    count: u32,
    commands: u32,
    late_first: u32,
    records: u32,
    screen: [f32; 2],
    /// the lab's `city_clusters`
    step: u32,
    /// candidates a phase at most
    limit: u32,
}

/// One list of the faces pass: its region of the draw buffer (in slots), its
/// word of the counters and the most commands it is drawn with.
#[derive(Clone, Copy, Debug)]
pub(crate) struct List {
    pub base: u32,
    pub word: u32,
    pub bound: u32,
}

/// A phase's lists in order, numbered one after the other. `None` if their
/// commands do not fit.
fn phase(lists: &[List], late_first: usize, records: u32, screen: (u32, u32), step: u32, limit: u32) -> Option<Phase> {
    if lists.len() > GROUPS {
        return None;
    }
    let mut p = Phase { groups: [[0; 4]; GROUPS], count: lists.len() as u32, commands: 0, late_first: late_first as u32, records, screen: [screen.0 as f32, screen.1 as f32], step, limit };
    for (g, l) in p.groups.iter_mut().zip(lists) {
        *g = [l.base, l.word, p.commands, l.bound];
        p.commands = p.commands.checked_add(l.bound).filter(|&n| n <= CAP)?;
    }
    Some(p)
}

/// Where each object's records are.
struct Table {
    alloc: RangeAlloc,
    /// per object its records' place, their number, and its step
    of: BTreeMap<u32, (u32, u32, u32)>,
    /// the records of each step's objects; their sum is `alloc.used`
    held: [u32; STEPS],
    /// per object the vertices its records' boxes hold, where they can be rewritten
    spans: BTreeMap<u32, std::ops::Range<u32>>,
    /// per object there was no room for, its records
    full: BTreeMap<u32, u32>,
}

impl Table {
    /// The records a phase at `step` may take.
    fn upto(&self, step: u32) -> u32 {
        self.held.iter().take(step as usize).sum()
    }
}

struct Kernels {
    sizes: wgpu::ComputePipeline,
    hide: wgpu::ComputePipeline,
    restore: wgpu::ComputePipeline,
    expand: wgpu::ComputePipeline,
    test_early: wgpu::ComputePipeline,
    test_late: wgpu::ComputePipeline,
    emit: wgpu::ComputePipeline,
    group_args: wgpu::ComputePipeline,
    /// up0, up1, top, down1, down0
    scan: [wgpu::ComputePipeline; 5],
}

/// One phase's uniforms, draws and groups.
struct Side {
    uniform: wgpu::Buffer,
    args: wgpu::Buffer,
    cull: wgpu::BindGroup,
    /// the commands' count, the records' count
    lengths: [wgpu::Buffer; 2],
    /// the prefix sums over the commands (`places`) and the candidates (`ranks`)
    scans: [wgpu::BindGroup; 2],
}

/// What the renderer hands over.
pub(crate) struct Init<'a> {
    /// The faces pass's shader (`city_bins::faces_source` of the general class);
    /// `None`: the kernels alone, for their test.
    pub faces: Option<String>,
    pub draw_layout: &'a wgpu::BindGroupLayout,
    pub look_layout: &'a wgpu::BindGroupLayout,
    pub hzb_layout: &'a wgpu::BindGroupLayout,
    /// the cull's uniform (`CullParams`)
    pub cull_params: &'a wgpu::Buffer,
    pub draws: &'a wgpu::Buffer,
    pub counters: &'a wgpu::Buffer,
    pub indices: &'a wgpu::Buffer,
    pub vertices: &'a wgpu::Buffer,
    pub objects: u32,
    pub materials: &'a [GpuMaterial],
}

/// What the models' table is made from, when the scene's geometry is known.
struct Kept {
    faces: Option<String>,
    draw_layout: wgpu::BindGroupLayout,
    look_layout: wgpu::BindGroupLayout,
    hzb_layout: wgpu::BindGroupLayout,
    cull_params: wgpu::Buffer,
    draws: wgpu::Buffer,
    counters: wgpu::Buffer,
}

/// The size of a table: its records, their stride, and the candidates a phase.
struct Shape {
    records: u32,
    stride: u64,
    limit: u32,
}

/// The lists of one frame.
pub(crate) struct Frame {
    /// commands and records, early and late
    commands: [u32; 2],
    /// 0: this table takes no part
    records: u32,
    pipeline: Option<wgpu::RenderPipeline>,
    models: Option<Box<Frame>>,
}

pub struct CityClusters {
    kernels: Kernels,
    render: Arc<OnceLock<wgpu::RenderPipeline>>,
    entries: wgpu::Buffer,
    records: wgpu::Buffer,
    hidden: wgpu::Buffer,
    sides: [Side; 2],
    /// the pulled clusters' vertex buffers; the models' is with their indices
    pull: Option<wgpu::BindGroup>,
    device: wgpu::Device,
    /// the drawn list, for the kernels' test to read
    #[cfg(test)]
    sides_visible: wgpu::Buffer,
    /// The materials with holes, by place in the material table.
    holes: Vec<bool>,
    table: Mutex<Table>,
    ring: Ring,
    frames: AtomicU64,
    /// bytes a record
    stride: u64,
    /// vertex ranges rewritten since the last frame
    touched: Mutex<Vec<std::ops::Range<u32>>>,
    /// the city's indices, put back after the models' draw
    city_indices: wgpu::Buffer,
    vertices: wgpu::Buffer,
    /// the models' table only: writes its indices
    indexed: Option<indexed::Indexed>,
    /// the pulled table only: what makes the models', and it (`--cluster-models`)
    kept: Option<Kept>,
    models: OnceLock<Box<CityClusters>>,
    /// what the models' load stored and took
    loaded: Value,
}

fn has_holes(m: &GpuMaterial) -> bool {
    // (`city_solid`'s `holes`: a cut-out, or a record whose own maps can cut)
    m.flags & crate::authored::F_ALPHA_MASK != 0 || m.emissive[3] < 0.0
}

/// The cull's kernels and the five of the prefix sum, and the two module sources.
#[cfg(test)]
pub(crate) fn cull_source() -> String {
    cull_source_for(false)
}

/// `indexed`: of the longer records.
fn cull_source_for(indexed: bool) -> String {
    let at = format!("const LIMIT: u32 = {CAP}u;");
    let src = crate::wgsl!("city_clusters.wgsl");
    assert!(src.contains(&at), "no {at}");
    let limit = LIMIT.load(Ordering::Relaxed).min(CAP);
    let mut src = src.replace(&at, &format!("const LIMIT: u32 = {limit}u;"));
    if indexed {
        let end = "    span: u32,\n};";
        assert!(src.contains(end), "no {end}");
        src = src.replacen(end, "    span: u32,\n    vertex_at: u32,\n    triangle_at: u32,\n    vertex_base: u32,\n    cone: u32,\n};", 1);
    }
    format!("{src}\n{}", crate::occlusion::OCCLUSION_WGSL)
}

pub(crate) fn scan_source() -> &'static str {
    crate::wgsl!("city_clusters/scan.wgsl")
}

/// The faces shader `faces` with the clusters' entry points.
pub(crate) fn faces_source(faces: &str) -> String {
    format!("{faces}\n{}", crate::wgsl!("city_clusters/faces.wgsl"))
}

fn buffer_entry(binding: u32, visibility: ShaderStages, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }, count: None }
}

fn bind(d: &wgpu::Device, layout: &wgpu::BindGroupLayout, at: &[(u32, &wgpu::Buffer)]) -> wgpu::BindGroup {
    let entries: Vec<_> = at.iter().map(|&(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }).collect();
    d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("city-clusters"), layout, entries: &entries })
}

impl CityClusters {
    pub(crate) fn new(d: &wgpu::Device, init: Init<'_>) -> Self {
        let kept = models_on().then(|| Kept {
            faces: init.faces.clone(),
            draw_layout: init.draw_layout.clone(),
            look_layout: init.look_layout.clone(),
            hzb_layout: init.hzb_layout.clone(),
            cull_params: init.cull_params.clone(),
            draws: init.draws.clone(),
            counters: init.counters.clone(),
        });
        let mut made = Self::table(d, init, Shape { records: TABLE, stride: size_of::<Record>() as u64, limit: CAP }, None);
        made.kept = kept;
        made
    }

    /// One table with its cull and its draw; `blocks`: the models', drawn from
    /// vertex lists.
    fn table(d: &wgpu::Device, init: Init<'_>, shape: Shape, blocks: Option<&indexed::Blocks>) -> Self {
        let buffer = |label: &str, size: u64, usage| {
            d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let storage = Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC;
        let entries = buffer("city-clusters-entries", u64::from(init.objects.max(1)) * 16, storage);
        let records = buffer("city-clusters-records", u64::from(shape.records) * shape.stride, storage);
        let hidden = buffer("city-clusters-hidden", u64::from(shape.records) * 4, storage);
        let places = buffer("city-clusters-places", SCAN_WORDS * 4, storage);
        let ranks = buffer("city-clusters-ranks", SCAN_WORDS * 4, storage);
        let candidates = buffer("city-clusters-candidates", u64::from(CAP) * 8, storage);
        let visible = buffer("city-clusters-visible", u64::from(CAP) * 16, storage);

        let uniform = wgpu::BufferBindingType::Uniform;
        let rw = wgpu::BufferBindingType::Storage { read_only: false };
        let ro = wgpu::BufferBindingType::Storage { read_only: true };
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries });
        let kinds = [uniform, uniform, rw, ro, ro, ro, rw, rw, rw, rw, rw, rw];
        let cull_entries: Vec<_> = kinds.iter().enumerate().map(|(k, &ty)| buffer_entry(k as u32, ShaderStages::COMPUTE, ty)).collect();
        let cull_layout = layout("city-clusters-cull", &cull_entries);
        let scan_layout = layout("city-clusters-scan", &[buffer_entry(0, ShaderStages::COMPUTE, rw), buffer_entry(1, ShaderStages::COMPUTE, uniform)]);
        let pull_layout = layout("city-clusters-pull", &[20, 21, 22].map(|k| buffer_entry(k, ShaderStages::VERTEX, ro)));

        let pipeline_layout = |groups: &[Option<&wgpu::BindGroupLayout>]| {
            d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("city-clusters"), bind_group_layouts: groups, immediate_size: 0 })
        };
        let cull = crate::pipeline_threads::module(d, Some("city_clusters.wgsl"), &cull_source_for(blocks.is_some()));
        let scan = crate::pipeline_threads::module(d, Some("city_clusters/scan.wgsl"), scan_source());
        let plain = pipeline_layout(&[Some(&cull_layout)]);
        let with_hzb = pipeline_layout(&[Some(&cull_layout), Some(init.hzb_layout)]);
        let scanned = pipeline_layout(&[Some(&scan_layout)]);
        let kernel = |module: &wgpu::ShaderModule, layout: &wgpu::PipelineLayout, entry: &str| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&format!("city-clusters-{entry}")),
                layout: Some(layout),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let kernels = Kernels {
            sizes: kernel(&cull, &plain, "sizes"),
            hide: kernel(&cull, &plain, "hide"),
            restore: kernel(&cull, &plain, "restore"),
            expand: kernel(&cull, &plain, "expand"),
            test_early: kernel(&cull, &plain, "test_early"),
            test_late: kernel(&cull, &with_hzb, "test_late"),
            emit: kernel(&cull, &plain, "emit"),
            group_args: kernel(&cull, &plain, "group_args"),
            scan: ["up0", "up1", "top", "down1", "down0"].map(|e| kernel(&scan, &scanned, e)),
        };
        let sides = std::array::from_fn(|_| {
            let phase = buffer("city-clusters-phase", size_of::<Phase>() as u64, Usage::UNIFORM | Usage::COPY_DST);
            let args = buffer("city-clusters-args", ARGS_WORDS * 4, storage | Usage::INDIRECT);
            let lengths = std::array::from_fn(|_| buffer("city-clusters-length", 16, Usage::UNIFORM | Usage::COPY_DST));
            let [a, b]: &[wgpu::Buffer; 2] = &lengths;
            let scans = [bind(d, &scan_layout, &[(0, &places), (1, a)]), bind(d, &scan_layout, &[(0, &ranks), (1, b)])];
            let cull = bind(d, &cull_layout, &[
                (0, &phase), (1, init.cull_params), (2, init.draws), (3, init.counters), (4, &entries), (5, &records),
                (6, &places), (7, &ranks), (8, &candidates), (9, &visible), (10, &args), (11, &hidden),
            ]);
            Side { uniform: phase, args, cull, lengths, scans }
        });
        // (the models' table: its indices' kernels, and what its vertex shader reads)
        let (indexed, pull_layout, pull) = match blocks {
            None => {
                let pull = bind(d, &pull_layout, &[(20, &visible), (21, init.indices), (22, init.vertices)]);
                (None, pull_layout, Some(pull))
            }
            Some(blocks) => {
                let most = LIMIT.load(Ordering::Relaxed).min(shape.limit);
                let [a, b]: &[Side; 2] = &sides;
                let indexed = indexed::Indexed::new(d, most, &visible, &records, [&a.args, &b.args], init.vertices, blocks);
                let layout = indexed.pull_layout.clone();
                (Some(indexed), layout, None)
            }
        };

        // The faces pipeline holds the city's whole vertex shader: built aside,
        // and until it is there the lists draw everything.
        let render: Arc<OnceLock<wgpu::RenderPipeline>> = Arc::default();
        let entries_of = if blocks.is_some() { ["vs_indexed", "fs_indexed"] } else { ["vs_cluster", "fs_cluster"] };
        let source = init.faces.as_deref().map(if blocks.is_some() { indexed::faces_source } else { faces_source });
        if let Some(source) = source {
            let faces_layout = pipeline_layout(&[Some(init.draw_layout), Some(init.look_layout), Some(&pull_layout)]);
            let (device, out) = (d.clone(), render.clone());
            std::thread::Builder::new()
                .name("city-clusters".into())
                .spawn(move || {
                    let built = crate::pipeline_threads::detach(|| {
                        crate::pipeline_threads::checked(&device, || Ok(faces_pipeline(&device, &faces_layout, &source, entries_of)))
                    })
                    .0;
                    match built {
                        Ok(p) => drop(out.set(p)),
                        Err(e) => eprintln!("city clusters: the faces shader did not build, the lists draw the kit: {e:#}"),
                    }
                })
                .expect("a thread for a shader");
        }

        Self {
            #[cfg(test)]
            sides_visible: visible.clone(),
            kernels,
            render,
            entries,
            records,
            hidden,
            sides,
            pull,
            device: d.clone(),
            holes: init.materials.iter().map(has_holes).collect(),
            table: Mutex::new(Table { alloc: RangeAlloc::new(shape.records), of: BTreeMap::new(), held: [0; STEPS], spans: BTreeMap::new(), full: BTreeMap::new() }),
            ring: Ring::new(d, 8),
            frames: AtomicU64::new(0),
            stride: shape.stride,
            touched: Mutex::new(vec![]),
            city_indices: init.indices.clone(),
            vertices: init.vertices.clone(),
            indexed,
            kept: None,
            models: OnceLock::new(),
            loaded: Value::Null,
        }
    }

    /// Forgets the records of objects `first .. first + n`: their draws go back
    /// to the lists.
    pub(crate) fn release(&self, queue: &wgpu::Queue, first: u32, n: u32) {
        let mut t = self.table.lock().unwrap();
        let gone: Vec<u32> = t.of.range(first..first.saturating_add(n)).map(|(&o, _)| o).collect();
        if let Some(m) = self.models.get() {
            m.release(queue, first, n);
        }
        let full: Vec<u32> = t.full.range(first..first.saturating_add(n)).map(|(&o, _)| o).collect();
        for object in full {
            t.full.remove(&object);
        }
        for object in gone {
            t.spans.remove(&object);
            let (at, records, step) = t.of.remove(&object).expect("listed above");
            t.alloc.free(at, records);
            t.held[step as usize - 1] -= records;
            queue.write_buffer(&self.entries, u64::from(object) * 16, &[0; 16]);
        }
    }

    /// The records of objects `first .. first + n` are now `placed`'s. An object
    /// with holes in a material, or for whose records there is no room, has none.
    pub(crate) fn set(&self, queue: &wgpu::Queue, first: u32, n: u32, palette_base: u32, placed: &[Placed]) {
        self.release(queue, first, n);
        let mut t = self.table.lock().unwrap();
        for p in placed {
            let holes = (0..256u32)
                .filter(|&k| p.range.palette[k as usize / 64] & (1 << (k % 64)) != 0)
                .any(|k| self.holes.get((palette_base + k) as usize).copied().unwrap_or(true));
            let records = p.range.records.len() as u32;
            if holes || records == 0 {
                continue;
            }
            let Some(at) = t.alloc.alloc(records) else {
                t.full.insert(p.object, records);
                continue;
            };
            t.of.insert(p.object, (at, records, p.step));
            t.held[p.step as usize - 1] += records;
            queue.write_buffer(&self.records, u64::from(at) * 32, bytemuck::cast_slice(&p.range.records));
            queue.write_buffer(&self.hidden, u64::from(at) * 4, &vec![0; records as usize * 4]);
            let records = records | (p.step - 1) << STEP_SHIFT;
            let entry = Entry { first_record: at, records, first_index: p.first_index, index_count: p.range.count };
            queue.write_buffer(&self.entries, u64::from(p.object) * 16, bytemuck::bytes_of(&entry));
        }
    }

    /// The city's static draws' records, from the tables the renderer uploads
    /// (`objects`' ids are their places). A draw with holes keeps to its list.
    pub(crate) fn load(&self, queue: &wgpu::Queue, objects: &[GpuObject], vertices: &[Vertex], indices: &[u32]) {
        for (object, o, step) in (0u32..).zip(objects).filter_map(|(object, o)| Some((object, o, static_step(o)?))) {
            let range = indices.get(o.first_index as usize..(o.first_index + o.index_count) as usize);
            let base = usize::try_from(o.base_vertex).ok().and_then(|b| vertices.get(b..));
            let Some(range) = range.zip(base).and_then(|(i, v)| cook_draw(o.object_kind(), v, i)) else { continue };
            let span = indices[o.first_index as usize..(o.first_index + o.index_count) as usize].iter().fold(u32::MAX..0, |s, &i| {
                let at = o.base_vertex as u32 + i;
                s.start.min(at)..s.end.max(at + 1)
            });
            self.set(queue, object, 1, o.material, &[Placed { object, first_index: o.first_index, range, step }]);
            let mut t = self.table.lock().unwrap();
            if t.of.contains_key(&object) {
                t.spans.insert(object, span);
            }
        }
        self.load_models(queue, objects, vertices, indices);
    }

    /// (`--cluster-models`) the models' table, made once from the scene's geometry.
    fn load_models(&self, queue: &wgpu::Queue, objects: &[GpuObject], vertices: &[Vertex], indices: &[u32]) {
        let Some(kept) = &self.kept else { return };
        // (the fragment stage reads the triangle's number, as the car wear does)
        if !self.device.features().contains(wgpu::Features::PRIMITIVE_INDEX) {
            return;
        }
        let start = std::time::Instant::now();
        let models = indexed::models(objects, vertices, indices, &self.holes);
        if models.records == 0 {
            return;
        }
        let cooked_ms = start.elapsed().as_secs_f64() * 1e3;
        let shape = Shape { records: models.records, stride: size_of::<indexed::Record>() as u64, limit: models.records.min(CAP) };
        let init = Init {
            faces: kept.faces.clone(),
            draw_layout: &kept.draw_layout,
            look_layout: &kept.look_layout,
            hzb_layout: &kept.hzb_layout,
            cull_params: &kept.cull_params,
            draws: &kept.draws,
            counters: &kept.counters,
            indices: &self.city_indices,
            vertices: &self.vertices,
            objects: objects.len() as u32,
            materials: &[],
        };
        let mut made = Self::table(&self.device, init, shape, Some(&models.blocks));
        made.fill(queue, &models);
        let blocks = &models.blocks;
        made.loaded = json!({
            "records": models.records,
            "record_bytes": u64::from(models.records) * made.stride,
            "vertex_list_bytes": blocks.refs.len() * 4,
            "corner_bytes": blocks.corners.len(),
            "stored_triangles": blocks.corners.len() / 3,
            "cut_and_box_ms": cooked_ms,
            "load_ms": start.elapsed().as_secs_f64() * 1e3,
        });
        let _ = self.models.set(Box::new(made));
    }

    /// Vertices `range` were rewritten: the clusters whose boxes hold one are
    /// never culled again. Taken up at the next frame.
    pub(crate) fn touched(&self, range: std::ops::Range<u32>) {
        self.touched.lock().unwrap().push(range.clone());
        if let Some(m) = self.models.get() {
            m.touched(range);
        }
    }

    fn apply_touched(&self, queue: &wgpu::Queue) {
        let ranges = std::mem::take(&mut *self.touched.lock().unwrap());
        if ranges.is_empty() {
            return;
        }
        let t = self.table.lock().unwrap();
        for (object, span) in &t.spans {
            if ranges.iter().any(|r| r.start < span.end && span.start < r.end)
                && let Some(&(at, records, _)) = t.of.get(object)
            {
                for k in 0..records {
                    // (`Record::moves`, the fourth word of either record)
                    queue.write_buffer(&self.records, u64::from(at + k) * self.stride + 12, bytemuck::bytes_of(&1u32));
                }
            }
        }
    }

    /// This frame's lists, or nothing if the lists have to draw everything: the
    /// shader is not built, nothing has records, or the commands do not fit.
    pub(crate) fn begin(&self, queue: &wgpu::Queue, early: &[List], late: &[List], screen: (u32, u32), step: u32) -> Option<Frame> {
        let own = self.render.get().cloned().and_then(|pipeline| {
            let mut frame = self.prepare(queue, early, late, screen, step)?;
            frame.pipeline = Some(pipeline);
            Some(frame)
        });
        let models = self.models.get().filter(|_| crate::lab::toggle_u32("cluster_models", 1) != 0)
            .and_then(|m| m.begin(queue, early, late, screen, step))
            .map(Box::new);
        match (own, models) {
            (Some(mut frame), models) => {
                frame.models = models;
                Some(frame)
            }
            (None, Some(models)) => Some(Frame { commands: [0; 2], records: 0, pipeline: None, models: Some(models) }),
            (None, None) => None,
        }
    }

    /// `begin` without the faces pipeline: what the kernels need.
    fn prepare(&self, queue: &wgpu::Queue, early: &[List], late: &[List], screen: (u32, u32), step: u32) -> Option<Frame> {
        self.apply_touched(queue);
        // (the models': more room for indices, if a frame before wanted more)
        if let Some(indexed) = &self.indexed
            && let Some((_, w)) = self.ring.latest()
        {
            indexed.grow(&self.device, w[0].max(w[4]));
        }
        let limit = self.indexed.as_ref().map_or(CAP, |i| i.sized.lock().unwrap().slots);
        // A phase has no more candidates than the records it may take.
        let records = self.table.lock().unwrap().upto(step).min(CAP);
        if records == 0 {
            return None;
        }
        let both: Vec<List> = early.iter().chain(late).copied().collect();
        let phases = [phase(early, early.len(), records, screen, step, limit)?, phase(&both, early.len(), records, screen, step, limit)?];
        for (side, p) in self.sides.iter().zip(&phases) {
            queue.write_buffer(&side.uniform, 0, bytemuck::bytes_of(p));
            for (b, n) in side.lengths.iter().zip([p.commands, records]) {
                queue.write_buffer(b, 0, bytemuck::cast_slice(&[n, 0, 0, 0]));
            }
        }
        Some(Frame { commands: phases.map(|p| p.commands), records, pipeline: None, models: None })
    }

    fn scan(&self, pass: &mut wgpu::ComputePass<'_>, group: &wgpu::BindGroup, n: u32) {
        let blocks = n.div_ceil(64);
        let tops = blocks.div_ceil(64);
        pass.set_bind_group(0, group, &[]);
        for (pipeline, groups) in self.kernels.scan.iter().zip([blocks.div_ceil(64), tops.div_ceil(64), 1, tops.div_ceil(64), blocks.div_ceil(64)]) {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(groups, 1, 1);
        }
    }

    fn cull(&self, pass: &mut wgpu::ComputePass<'_>, frame: &Frame, late: Option<&wgpu::BindGroup>) {
        let k = usize::from(late.is_some());
        let side = &self.sides[k];
        let (commands, records) = (frame.commands[k], frame.records);
        let run = |pass: &mut wgpu::ComputePass<'_>, pipeline, n: u32| {
            pass.set_bind_group(0, &side.cull, &[]);
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(n.div_ceil(64), 1, 1);
        };
        run(pass, &self.kernels.sizes, commands);
        self.scan(pass, &side.scans[0], commands);
        run(pass, &self.kernels.hide, commands);
        run(pass, &self.kernels.expand, commands);
        match late {
            Some(hzb) => {
                pass.set_bind_group(1, hzb, &[]);
                run(pass, &self.kernels.test_late, records);
            }
            None => run(pass, &self.kernels.test_early, records),
        }
        self.scan(pass, &side.scans[1], records);
        run(pass, &self.kernels.emit, records);
        run(pass, &self.kernels.group_args, 1);
        if let Some(indexed) = &self.indexed {
            indexed.encode(pass, k == 1);
        }
    }

    /// Before the early faces pass, after the early cull: hides the clustered
    /// commands and writes the early draws.
    pub(crate) fn early(&self, enc: &mut wgpu::CommandEncoder, frame: &Frame) {
        if let Some((m, f)) = self.models.get().zip(frame.models.as_deref()) {
            m.early(enc, f);
        }
        if frame.records == 0 {
            return;
        }
        for side in &self.sides {
            enc.clear_buffer(&side.args, 0, None);
        }
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("city-clusters-early"), timestamp_writes: crate::pass_stamps::stamp("city-clusters-early").compute() });
        self.cull(&mut pass, frame, None);
    }

    /// In the late cull's pass, after it, with the pyramid's group.
    pub(crate) fn late(&self, pass: &mut wgpu::ComputePass<'_>, frame: &Frame, hzb: &wgpu::BindGroup) {
        if frame.records != 0 {
            self.cull(pass, frame, Some(hzb));
        }
        if let Some((m, f)) = self.models.get().zip(frame.models.as_deref()) {
            m.late(pass, f, hzb);
        }
    }

    /// After the late faces pass: the hidden commands draw again (the lists that
    /// follow are the classes' cut-outs), and the frame's counts are copied out.
    pub(crate) fn restore(&self, enc: &mut wgpu::CommandEncoder, frame: &Frame) {
        if let Some((m, f)) = self.models.get().zip(frame.models.as_deref()) {
            m.restore(enc, f);
        }
        if frame.records == 0 {
            return;
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("city-clusters-restore"), timestamp_writes: crate::pass_stamps::stamp("city-clusters-restore").compute() });
            pass.set_bind_group(0, &self.sides[1].cull, &[]);
            pass.set_pipeline(&self.kernels.restore);
            pass.dispatch_workgroups(frame.commands[1].div_ceil(64), 1, 1);
        }
        let stats = GROUPS as u64 * 16;
        self.ring.record(enc, &[(&self.sides[0].args, stats, 16), (&self.sides[1].args, stats, 16)]);
        self.frames.fetch_add(1, Ordering::Relaxed);
    }

    /// One list's clusters: group `group` of the early (`late` false) or late
    /// phase. Leaves its own pipeline and group 2.
    pub(crate) fn draw(&self, pass: &mut wgpu::RenderPass<'_>, frame: &Frame, late: bool, group: usize) {
        if frame.records != 0 {
            pass.set_pipeline(frame.pipeline.as_ref().expect("a frame from `begin`"));
            match &self.indexed {
                None => {
                    pass.set_bind_group(2, self.pull.as_ref().expect("the pulled table's"), &[]);
                    pass.draw_indirect(&self.sides[usize::from(late)].args, 16 * group as u64);
                }
                Some(indexed) => {
                    let sized = indexed.sized.lock().unwrap();
                    pass.set_bind_group(2, &sized.pull, &[]);
                    pass.set_index_buffer(sized.indices.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed_indirect(indexed.draws(late), 20 * group as u64);
                    pass.set_index_buffer(self.city_indices.slice(..), wgpu::IndexFormat::Uint32);
                }
            }
        }
        if let Some((m, f)) = self.models.get().zip(frame.models.as_deref()) {
            m.draw(pass, f, late, group);
        }
    }

    /// What the last encoded frame's kernels counted, early and late
    /// (candidates, clusters drawn, triangles, commands left to the lists),
    /// read from the GPU now. The status's counts are of an earlier frame.
    #[cfg(test)]
    pub(crate) fn last_counts(&self, ctx: &crate::GpuContext) -> [[u32; 4]; 2] {
        let own = self.sides.each_ref().map(|side| {
            let out = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: Usage::MAP_READ | Usage::COPY_DST, mapped_at_creation: false });
            let mut enc = ctx.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&side.args, GROUPS as u64 * 16, &out, 0, 16);
            ctx.queue.submit([enc.finish()]);
            let words: Vec<u32> = bytemuck::pod_collect_to_vec(&crate::read_mapped(ctx, &out).expect("the counts"));
            std::array::from_fn(|k| words[k])
        });
        // (the models' too, while they take part)
        match self.models.get().filter(|_| crate::lab::toggle_u32("cluster_models", 1) != 0) {
            None => own,
            Some(m) => {
                let more = m.last_counts(ctx);
                std::array::from_fn(|p| std::array::from_fn(|k| own[p][k] + more[p][k]))
            }
        }
    }

    fn status(&self) -> Value {
        let (objects, records, held, full) = {
            let t = self.table.lock().unwrap();
            (t.of.len(), t.alloc.used, t.held, [t.full.len() as u64, t.full.values().map(|&n| u64::from(n)).sum()])
        };
        let phase = |w: &[u32]| {
            json!({ "candidates": w[0], "drawn": w[1], "triangles": w[2], "padding_corners": (w[1] as u64 * 384).saturating_sub(w[2] as u64 * 3), "commands_left_to_lists": w[3] })
        };
        let mut status = json!({
            "frames": self.frames.load(Ordering::Relaxed),
            "ready": self.render.get().is_some() && self.models.get().is_none_or(|m| m.render.get().is_some()),
            "table_objects": objects,
            "table_records": records,
            "table_records_by_step": held,
            // no room in the table: drawn by their lists
            "table_full_objects": full[0],
            "table_full_records": full[1],
        });
        if let Some((age, w)) = self.ring.latest() {
            status["age_frames"] = age.into();
            status["early"] = phase(&w[..4]);
            status["late"] = phase(&w[4..8]);
        }
        if let Some(m) = self.models.get() {
            let mut models = m.status();
            models["load"] = m.loaded.clone();
            if let Some(i) = &m.indexed {
                models["index_slots"] = i.sized.lock().unwrap().slots.into();
                models["index_grown"] = i.grown.load(Ordering::Relaxed).into();
                models["gpu_bytes_with_pools"] = i.bytes().into();
            }
            status["models"] = models;
        }
        status
    }
}

fn faces_pipeline(d: &wgpu::Device, layout: &wgpu::PipelineLayout, source: &str, [vertex, fragment]: [&str; 2]) -> wgpu::RenderPipeline {
    let module = crate::pipeline_threads::module(d, Some("city-clusters-faces"), source);
    d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("city-clusters-faces"),
        layout: Some(layout),
        vertex: wgpu::VertexState { module: &module, entry_point: Some(vertex), compilation_options: Default::default(), buffers: &[] },
        // (as `city_bins::faces_pipeline`: both sides, the nearer depth wins, the first of equals stays)
        primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: crate::DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Greater),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some(fragment), compilation_options: Default::default(), targets: &[Some(crate::city_bins::IDS.into())] }),
        multiview_mask: None,
        cache: None,
    })
}

impl crate::Renderer {
    /// (`--city-clusters`) the table and the frame's counts; `None` without them.
    pub fn city_clusters_status(&self) -> Option<Value> {
        Some(self.city_clusters()?.status())
    }

    pub(crate) fn city_clusters(&self) -> Option<&CityClusters> {
        self.city_bins.as_ref()?.clusters.as_ref()
    }
}
