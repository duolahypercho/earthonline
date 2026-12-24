//! `--city-bins`: every pixel of the opaque city runs a shader made for its
//! material.
//!
//! The city's shaders each hold every surface their class can have. A pixel
//! needs one of them, but pays for all: Apple's compiler keeps room in memory
//! for the values of the largest path, and the pixel writes and reads them. A
//! shader with one material built in has a fraction of the code and of that
//! memory. The draws cannot choose it, since one object holds many materials,
//! and to draw the city once for each would cost more than it saves.
//!
//! So the opaque city is drawn in two steps:
//!
//! 1. The lists as before, in the same order, with a shader that writes the
//!    depth and which face won the pixel (`IDS`). Early, then the pyramid and
//!    the late cull, then late.
//! 2. A compute pass gathers the faces on screen into one list for each shader
//!    (`BINS` of them; `city_bins.wgsl`), and each list is drawn with its
//!    shader. A pixel runs its own face's material, once.
//!
//! The second draw runs the city's vertex and fragment shaders over the same
//! triangles, so what a face interpolates, and the differences between the
//! pixels of a quad, are the ones of the ordinary draw. Cut-outs have no face
//! in step 1: after step 2 their class is drawn as before.
//!
//! Every list has a bin with its class's whole shader. Which materials get one
//! of their own follows from what is on screen (`Choice`): one pixel in 64 is
//! counted, and the shaders are built on worker threads. Until one is ready its
//! faces stay in the list's bin, and until all of those are ready the city is
//! drawn as before.
//!
//! It needs the traced G-buffer, the city's classes, occlusion culling, no
//! multisampling, `--city-depth-first` (its shaders and these compute a
//! position the same way) and page requests that no hidden fragment makes
//! (`--vt-visible-feedback`, or no virtual textures).
use crate::live_game::CityRecipe;
use crate::{CLASS_WORD, ClassPipelines, GpuMaterial, GpuObject, NEAR_WORD, look, pipeline_threads};
use signature::{KINDS, Known};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use wgpu::{BufferUsages as Usage, RenderPipeline, ShaderStages, TextureView};

pub(crate) mod signature;
pub mod folds; // (`--city-bin-folds`)
pub mod surfaces; // (`--city-surface-shaders`)
pub(crate) mod traced_near; // (`--drop-replaced-light`)
pub mod old_light; // (`--drop-replaced-light`)
#[cfg(test)]
pub(crate) mod gpu_tests;
#[cfg(test)]
mod tests;

pub const SWITCHES: [&str; 2] = ["--city-bins", "--no-city-bins"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.fold(false, |on, arg| match arg.as_ref() {
        "--city-bins" => true,
        "--no-city-bins" => false,
        _ => on,
    })
}

/// Whether the renderers made from now on have the bins; by default the command line's.
static ON: OnceLock<AtomicBool> = OnceLock::new();

fn cell() -> &'static AtomicBool {
    ON.get_or_init(|| AtomicBool::new(requested(std::env::args())))
}

pub fn on() -> bool {
    cell().load(Ordering::Relaxed)
}

/// Overrides the command line, for tests.
pub fn set_on(on: bool) {
    cell().store(on, Ordering::Relaxed);
}

/// Shaders at most, those of the lists among them (`city_bins.wgsl` `BINS`).
const BINS: usize = 64;
/// The face a pixel shows: object + 1, its triangle in the draw.
pub(crate) const IDS: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Uint;

/// One of the opaque city's lists: its class, whether no interior volume
/// reaches its objects, and the early and late list's region of the draw buffer
/// and word of the counters.
struct List {
    name: &'static str,
    class: u32,
    free: bool,
    regions: [u32; 2],
    words: [u32; 2],
}

const fn list(name: &'static str, class: u32, free: bool, region: u32, words: [usize; 2]) -> List {
    // (the general class's late list is not next to its early one)
    List { name, class, free, regions: [region, if region == 0 { 2 } else { region + 1 }], words: [words[0] as u32, words[1] as u32] }
}

const CLASS: usize = CLASS_WORD as usize;
const NEAR: usize = NEAR_WORD as usize;

/// In the order the city pass draws them: where two faces have one depth, the
/// first stays.
const LISTS: [List; 7] = [
    list("general-free", look::CITY_GENERAL, true, 0, [0, 10]),
    list("general", look::CITY_GENERAL, false, 11, [NEAR, NEAR + 1]),
    list("street-free", look::CITY_STREET, true, 3, [CLASS, CLASS + 1]),
    list("street", look::CITY_STREET, false, 13, [NEAR + 2, NEAR + 3]),
    list("landmark", look::CITY_LANDMARK, false, 5, [CLASS + 2, CLASS + 3]),
    list("special", look::CITY_SPECIAL, false, 7, [CLASS + 4, CLASS + 5]),
    list("glass", look::CITY_GLASS, false, 9, [CLASS + 6, CLASS + 7]),
];

/// Whether the city has the list: one without opaque glass builds no shader for it.
fn listed(recipe: &CityRecipe, l: &List) -> bool {
    match l.class {
        look::CITY_SPECIAL => recipe.special_active,
        look::CITY_GLASS => recipe.glass_active,
        look::CITY_LANDMARK => true,
        _ => l.free || recipe.volume_classes,
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    object_count: u32,
    width: u32,
    height: u32,
    words: u32,
    materials: u32,
    records: u32,
    /// (`--city-surface-shaders`) 1: this frame's triangles go by their surface too.
    surfaces: u32,
    /// (`--city-bin-folds`) the bits of this frame.
    folds: u32,
    kinds: [u32; KINDS],
    lists: [[u32; 4]; 2 * LISTS.len()],
    classes: [u32; 16],
}

/// `State` of city_bins.wgsl in words: frame, words, total, crowded, unknown, then its three lists
/// of a word a bin, then the kinds without a class and their pixels.
const HEAD: usize = 5;
const LOOSE: usize = 16;
const STATE: usize = HEAD + 3 * BINS + 2 * LOOSE;
/// The bytes of `State` cleared every frame: all but the frame's number and the last two lists.
const FRAME_CLEAR: std::ops::Range<u64> = 4..4 * (HEAD + 3 * BINS) as u64;
/// The bytes cleared when a look has copied them, as `seen` is: those lists add up over the
/// same frames as `seen`, so the two can be weighed against each other.
const LOOK_CLEAR: std::ops::Range<u64> = FRAME_CLEAR.end..4 * STATE as u64;

/// A look's counts (`words`: `State`, then `seen`) into the pixels kept by place in `table` and
/// by kind without a class; half of each look's count stays for the next.
fn tally(words: &[u32], weight: &mut HashMap<u32, f32>, loose: &mut HashMap<u32, f32>) {
    let (state, seen) = words.split_at(STATE);
    for kept in [&mut *weight, &mut *loose] {
        kept.values_mut().for_each(|w| *w *= 0.5);
        kept.retain(|_, w| *w > 0.01);
    }
    for (key, &n) in seen.iter().enumerate().filter(|(_, n)| **n > 0) {
        *weight.entry(key as u32).or_default() += n as f32;
    }
    let (kinds, pixels) = state[HEAD + 3 * BINS..].split_at(LOOSE);
    for (&kind, &n) in kinds.iter().zip(pixels).filter(|(_, n)| **n > 0) {
        *loose.entry(kind).or_default() += n as f32;
    }
}
/// `commands`: a draw for each bin, then the dispatch of `scatter`.
const DISPATCH: u64 = 16 * BINS as u64;

/// What the renderer hands over.
pub(crate) struct Init<'a> {
    pub recipe: Arc<CityRecipe>,
    pub draw_layout: &'a wgpu::BindGroupLayout,
    pub look_layout: &'a wgpu::BindGroupLayout,
    pub ownership_layout: Option<&'a wgpu::BindGroupLayout>,
    /// The pipelines these bins stand in for. Others (a lab's other side) have none.
    pub classes: &'a ClassPipelines,
    pub materials: &'a [GpuMaterial],
    pub objects: &'a [GpuObject],
    pub object_buf: &'a wgpu::Buffer,
    pub draw_buf: &'a wgpu::Buffer,
    pub counter_buf: &'a wgpu::Buffer,
    pub index_buf: &'a wgpu::Buffer,
    pub vertex_buf: &'a wgpu::Buffer,
    /// (`--city-clusters`) the cull's uniform and the pyramid test's layout
    pub cull_params: &'a wgpu::Buffer,
    pub hzb_layout: &'a wgpu::BindGroupLayout,
}

/// The targets and groups of one picture size.
struct Targets {
    size: (u32, u32),
    ids: TextureView,
    entries: wgpu::Buffer,
    sort: wgpu::BindGroup,
    draw: wgpu::BindGroup,
    bytes: u64,
}

/// The list's pipeline of the city's G-buffer pass.
fn own<'a>(l: &List, p: &'a ClassPipelines) -> Option<&'a RenderPipeline> {
    match l.class {
        look::CITY_STREET if l.free => Some(&p.street),
        look::CITY_STREET => p.street_near.as_ref(),
        look::CITY_LANDMARK => Some(&p.landmark),
        look::CITY_SPECIAL => p.special.as_ref(),
        look::CITY_GLASS => p.glass.as_ref(),
        _ if l.free => Some(&p.general),
        _ => p.general_near.as_ref(),
    }
}

/// What every pass of one frame by bins uses.
pub(crate) struct Frame {
    targets: Arc<Targets>,
    faces: [RenderPipeline; 2],
    bins: Vec<(u64, RenderPipeline)>,
    /// (`--drop-replaced-light`) near triangles run their near shaders this frame: the
    /// composite writes `kept` and `old_light` follows it.
    pub(crate) near: bool,
}

/// (`--drop-replaced-light`) What the small pass after the composite is made of.
struct Old {
    mark: wgpu::ComputePipeline,
    args: wgpu::ComputePipeline,
    textures: wgpu::BindGroupLayout,
    draw: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
}

impl Frame {
    /// Step 1's pipeline for a list. `cuts`: its own shader can drop fragments.
    pub(crate) fn faces(&self, cuts: bool) -> &RenderPipeline {
        &self.faces[usize::from(cuts)]
    }
}

struct Kernels {
    record: wgpu::ComputePipeline,
    mark: wgpu::ComputePipeline,
    args: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
}

pub(crate) struct CityBins {
    /// (`--drop-replaced-light`)
    old: Option<Old>,
    /// whether this frame's triangles may be near (`set_near`)
    near: AtomicBool,
    device: wgpu::Device,
    recipe: Arc<CityRecipe>,
    general: RenderPipeline,
    materials: Arc<Vec<GpuMaterial>>,
    /// Each list's shader, whole.
    sources: Vec<Option<Arc<str>>>,
    /// The lists whose shader can drop fragments.
    cuts: [bool; LISTS.len()],
    layout: wgpu::PipelineLayout,
    kernels: Kernels,
    sort_layout: wgpu::BindGroupLayout,
    args_group: wgpu::BindGroup,
    draw_layout: wgpu::BindGroupLayout,
    /// The start's; what the shaders read is `Choice::params`, in `uniform`.
    params: Params,
    uniform: wgpu::Buffer,
    /// objects, draws, counters, indices, vertices
    city: [wgpu::Buffer; 5],
    material_class: wgpu::Buffer,
    /// (`--city-bin-folds`) the sealed boxes, and the objects as they were made.
    seals: wgpu::Buffer,
    objects: Vec<GpuObject>,
    drop_light: bool,
    table: wgpu::Buffer,
    records: wgpu::Buffer,
    marks: wgpu::Buffer,
    state: wgpu::Buffer,
    seen: wgpu::Buffer,
    commands: wgpu::Buffer,
    targets: Mutex<Option<Arc<Targets>>>,
    looks: [Look; 3],
    /// (`--city-clusters`) the kit's walls drawn by cluster in step 1
    pub(crate) clusters: Option<crate::city_clusters::CityClusters>,
    choice: Mutex<Choice>,
    frames: AtomicU64,
}

/// A copy of `state` and `seen` on its way to the CPU.
struct Look {
    buf: wgpu::Buffer,
    stage: Arc<AtomicU8>,
}

const FREE: u8 = 0;
const COPIED: u8 = 1;
const MAPPING: u8 = 2;
const MAPPED: u8 = 3;

/// Frames between two looks at what is on screen.
const LOOK_EVERY: u64 = 16;
/// The share of the city's pixels that is worth a shader.
const SHARE: f32 = 0.002;
/// Materials' shaders being built at a time.
const AT_ONCE: usize = 4;
/// Looks without a kind after which another may have its class: some ten seconds at 100 frames a second.
const CLASS_REST: u32 = 64;
/// A kind without a class takes the class of the kind with the fewest pixels when it covers this
/// many times as many, and at least this share of the city's, look after look. A kind that was
/// given a class keeps it at least as long as the other had to wait, so its pixels are counted
/// before it is measured against the next: two kinds never hand one class to and fro.
const CLAIM_FACTOR: f32 = 2.0;
const CLAIM_SHARE: f32 = 0.02;
/// (`--lamp-kinds`) The share of the city's pixels that is worth a second shader.
const LAMP_SHARE: f32 = 0.02;

/// Where a finished pipeline goes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Place {
    Faces(usize),
    Bin(usize),
    /// (`--drop-replaced-light`) a list's old-light-only shader
    Old(usize),
    /// (`--lamp-kinds`) a material's shader with the lamp loop of interior tubes
    Lamps(u32),
}

/// The `u64`: [`Choice::epoch`] when it was asked for.
type Built = (Place, u64, anyhow::Result<RenderPipeline>);

/// One bin: the place in `table` of the material it is for (none for a list's
/// own), and its shader once it is built.
struct Bin {
    key: Option<u32>,
    pipeline: Option<RenderPipeline>,
}

/// Which materials have a shader, and what the screen shows of the others.
struct Choice {
    /// With the picture's size and the kinds met so far.
    params: Params,
    faces: [Option<RenderPipeline>; 2],
    bins: Vec<Option<Bin>>,
    /// Every material's shader built so far: one that returns to the screen has it at once.
    kept: HashMap<u32, RenderPipeline>,
    /// Materials without a shader of their own: their list's bin keeps them.
    failed: HashSet<u32>,
    /// (`--drop-replaced-light`) the lists' old-light-only shaders
    old: Vec<Option<RenderPipeline>>,
    /// (`--lamp-kinds`) by place in `table`: the material's second shader, `None` while it is built.
    lamps: HashMap<u32, Option<RenderPipeline>>,
    /// Materials whose second shader did not build: they keep their first.
    lampless: HashSet<u32>,
    /// Pixels a look, by place in `table`; half of each look's count stays for the next.
    weight: HashMap<u32, f32>,
    /// (`--city-bin-folds`) counts the changes of the bits: a shader of a bin asked for before
    /// the last one is for other folds, and is dropped when it arrives.
    epoch: u64,
    /// Which record has which class, and what each class claims (folds.rs).
    classes: folds::Classes,
    /// (`--city-bin-folds`) what `material_class` was last written for: the bits and the boxes.
    folded: (u32, Vec<folds::SealBox>),
    /// A record or a tag was written: `material_class` is out of date.
    edited: bool,
    sender: mpsc::Sender<Built>,
    built: mpsc::Receiver<Built>,
    /// The last look: triangles on screen, objects without marks, and the triangles in each bin.
    triangles: u32,
    crowded: u32,
    /// 1 + a kind word on screen that had no class then.
    unnamed: u32,
    /// Looks since each kind class was last on screen.
    unseen: [u32; KINDS],
    /// Looks each class has had its kind.
    held: [u32; KINDS],
    /// Pixels a look of each kind without a class (kind word + 1), as `weight`.
    loose: HashMap<u32, f32>,
    claim: Claim,
    /// Looks to pass over: they counted, at least in part, before a class changed its kind.
    stale: usize,
    /// The shaders of kinds that gave up their class, by kind word and place in `table` less the
    /// class: a kind that returns has them at once.
    shelf: HashMap<(u32, u32), RenderPipeline>,
    /// Classes that changed their kind so far.
    replaced: u32,
    counts: Vec<u32>,
}

impl Choice {
    fn building(&self) -> usize {
        self.bins.iter().flatten().filter(|b| b.pipeline.is_none()).count()
    }

    /// A free bin, or one whose material has left the screen.
    fn room(&self) -> Option<usize> {
        let gone = |b: &Bin| b.pipeline.is_some() && b.key.is_some_and(|k| !self.weight.contains_key(&k));
        let bins = || (LISTS.len()..BINS).map(|i| (i, &self.bins[i]));
        let free = bins().find(|(_, b)| b.is_none());
        free.or_else(|| bins().find(|(_, b)| b.as_ref().is_some_and(gone))).map(|(i, _)| i)
    }
}

/// The label of list `name`'s shader, or of its shader for one material.
fn label_of(name: &str, known: Option<Known>) -> String {
    match known {
        Some(k) if k.folds != 0 => format!("city-bin-{name}-{:x}-{}+{:x}", k.kind, k.record, k.folds),
        Some(k) => format!("city-bin-{name}-{:x}-{}", k.kind, k.record),
        None => format!("city-bin-{name}"),
    }
}

/// A pane: no near shader (`pbr_glass` and the glass blocks read the reflection).
fn pane(m: &GpuMaterial) -> bool {
    m.flags & (crate::authored::F_GLASS | crate::authored::F_BLEND) != 0
}

/// How many kinds may have a class at a time: all there are (the lab's `city_kind_classes`: fewer).
fn kind_classes() -> usize {
    (crate::lab::toggle_u32("city_kind_classes", KINDS as u32 - 1) as usize).clamp(1, KINDS - 1)
}

/// The class for a kind that has none: a free one, else the one unseen longest, if that is long
/// enough. `busy`: a bit for each class that must keep its kind.
fn class_for(kinds: &[u32; KINDS], unseen: &[u32; KINDS], busy: u32) -> Option<usize> {
    let classes = 1..=kind_classes();
    let rest = crate::lab::toggle_u32("city_class_rest", CLASS_REST);
    classes.clone().find(|&k| kinds[k] == 0).or_else(|| {
        classes.filter(|&k| unseen[k] >= rest && busy & 1 << k == 0).max_by_key(|&k| (unseen[k], std::cmp::Reverse(k)))
    })
}

/// The kind that has been waiting for a class of a kind still on screen.
#[derive(Default)]
struct Claim {
    kind: u32,
    looks: u32,
}

impl Claim {
    /// One look: `cover` the pixels of each class's kind, `held` the looks each has had its class,
    /// `loose` the largest kind without one (kind word + 1) and its pixels, `all` every pixel
    /// counted. The class to take once `loose` has covered clearly more than the least for
    /// `wait` looks running; `busy` classes keep their kinds.
    fn look(
        &mut self,
        kinds: &[u32; KINDS],
        cover: &[f32; KINDS],
        held: &[u32; KINDS],
        loose: Option<(u32, f32)>,
        all: f32,
        busy: u32,
        wait: u32,
    ) -> Option<usize> {
        let least = (1..=kind_classes())
            .filter(|&k| kinds[k] != 0 && held[k] >= wait && busy & 1 << k == 0)
            .min_by(|&a, &b| cover[a].total_cmp(&cover[b]).then(a.cmp(&b)));
        let claim = least.zip(loose).filter(|&(k, (kind, pixels))| {
            !kinds.contains(&kind) && pixels > CLAIM_FACTOR * cover[k] && pixels >= CLAIM_SHARE * all
        });
        let Some((class, (kind, _))) = claim else {
            *self = Self::default();
            return None;
        };
        if self.kind != kind {
            *self = Self { kind, looks: 0 };
        }
        self.looks += 1;
        if self.looks < wait {
            return None;
        }
        *self = Self::default();
        Some(class)
    }
}

/// Looks a kind has to cover clearly more, and keeps a class it took: at least four, for the
/// counts (half of each look's stays for the next) to say what is on screen.
fn claim_wait() -> u32 {
    crate::lab::toggle_u32("city_class_rest", CLASS_REST).max(4)
}

fn storage(read_only: bool) -> wgpu::BindingType {
    wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None }
}

const IDS_BINDING: wgpu::BindingType = wgpu::BindingType::Texture {
    sample_type: wgpu::TextureSampleType::Uint,
    view_dimension: wgpu::TextureViewDimension::D2,
    multisampled: false,
};

impl CityBins {
    pub(crate) fn new(d: &wgpu::Device, queue: &wgpu::Queue, init: &Init<'_>) -> Option<Self> {
        let recipe = init.recipe.clone();
        let limits = d.limits();
        let fits = recipe.rt_live
            && recipe.sample_count == 1
            && !recipe.debug_ids
            && recipe.solid.is_some()
            && (recipe.requests == Some(true) || !crate::virtual_texture::enabled())
            && d.features().contains(wgpu::Features::PRIMITIVE_INDEX)
            && limits.max_storage_buffers_per_shader_stage >= 14
            && limits.max_inter_stage_shader_variables >= 16
            && init.objects.len() < 1 << 24;
        if !fits {
            eprintln!("city bins: not with these settings (they need the traced G-buffer, --city-depth-first and --vt-visible-feedback); the city is drawn by class");
            return None;
        }
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry { binding, visibility, ty, count: None };
        let sort_entries: Vec<_> = (0..16)
            .map(|binding| {
                let ty = match binding {
                    0 | 15 => wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    8 => IDS_BINDING,
                    b => storage(b < 8),
                };
                entry(binding, ShaderStages::COMPUTE, ty)
            })
            .collect();
        let group_layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries });
        let sort_layout = group_layout("city-bins-sort", &sort_entries);
        let args_layout = group_layout("city-bins-args", &[entry(0, ShaderStages::COMPUTE, storage(false))]);
        let draw_layout = group_layout("city-bins-draw", &[
            entry(0, ShaderStages::FRAGMENT, IDS_BINDING),
            entry(1, ShaderStages::VERTEX, storage(true)),
            entry(2, ShaderStages::VERTEX, storage(true)),
            entry(3, ShaderStages::VERTEX, storage(true)),
        ]);
        let layout = |label, groups: &[Option<&wgpu::BindGroupLayout>]| {
            d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: groups, immediate_size: 0 })
        };
        // (`--drop-replaced-light`) not beside the path tracer, whose composite reads A compact
        let drop_light = old_light::requested() && !look::shader_features().path_trace;
        let near_kernel = drop_light.then(|| old_light::kernel(true)).flatten();
        let drop_light = near_kernel.is_some();
        let kernel_src = near_kernel.or_else(|| old_light::kernel(false))?;
        let module = pipeline_threads::module(d, Some("city_bins.wgsl"), &kernel_src);
        let plain = layout("city-bins-sort", &[Some(&sort_layout)]);
        let with_args = layout("city-bins-args", &[Some(&sort_layout), Some(&args_layout)]);
        let kernel = |entry: &str, layout: &wgpu::PipelineLayout| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&format!("city-bins-{entry}")),
                layout: Some(layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let kernels = Kernels { record: kernel("record", &plain), mark: kernel("mark", &plain), args: kernel("args", &with_args), scatter: kernel("scatter", &plain) };
        let buffer = |label: &str, size: u64, usage| {
            d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(4), usage, mapped_at_creation: false })
        };
        let filled = |label: &str, words: &[u32]| {
            let b = buffer(label, 4 * words.len() as u64, Usage::STORAGE | Usage::COPY_DST);
            queue.write_buffer(&b, 0, bytemuck::cast_slice(words));
            b
        };
        let materials = if init.materials.is_empty() { vec![GpuMaterial::vertex_colour()] } else { init.materials.to_vec() };
        let mut classes = folds::Classes::new(&materials, if folds::asked() || folds::bits() != 0 { folds::SPARE } else { 0 });
        let marks = mark_words(init.objects, init.index_buf.size() / 4);
        if 4 * marks > limits.max_storage_buffer_binding_size.min(limits.max_buffer_size) {
            eprintln!("city bins: too many triangles to mark ({} MB); the city is drawn by class", marks >> 18);
            return None;
        }
        let mut params = Params {
            object_count: init.objects.len() as u32,
            width: 0,
            height: 0,
            words: marks as u32,
            materials: classes.one.len() as u32,
            records: materials.len() as u32,
            surfaces: 0,
            folds: 0,
            kinds: [0; KINDS],
            lists: [[0; 4]; 2 * LISTS.len()],
            classes: [0; 16],
        };
        for (k, kind) in signature::kinds(init.objects).into_iter().take(kind_classes()).enumerate() {
            params.kinds[k + 1] = kind.wrapping_add(1);
        }
        for (i, l) in LISTS.iter().enumerate() {
            for late in 0..2 {
                params.classes[l.regions[late] as usize] = i as u32;
                params.lists[2 * i + late] = [l.regions[late], l.words[late], 0, 0];
            }
        }
        // Until its material has a shader, a face goes to its list's bin.
        let places = KINDS * classes.one.len();
        // (`--drop-replaced-light`: every place twice, the second for its near triangles)
        let kinds_of_bin = 1 + usize::from(drop_light);
        let table: Vec<u32> = (0..kinds_of_bin * LISTS.len() * places).map(|key| (key / places % LISTS.len()) as u32).collect();
        let table_bytes = 4 * table.len() as u64;
        let commands = buffer("city-bins-commands", DISPATCH + 12, Usage::STORAGE | Usage::INDIRECT);
        let args_group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("city-bins-args"),
            layout: &args_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: commands.as_entire_binding() }],
        });
        let traced = |l: &List| recipe.traced_source(&materials, l.class, l.free && recipe.volume_classes);
        let general = traced(&LISTS[0]);
        let faces = faces_source(general.clone(), init.ownership_layout.is_some());
        let mut cuts = [false; LISTS.len()];
        let sources: Vec<Option<Arc<str>>> = LISTS
            .iter()
            .enumerate()
            .map(|(i, l)| listed(&recipe, l).then(|| {
                let src = if i == 0 { general.clone() } else { traced(l) };
                classes.cases.extend(folds::cases(&src));
                cuts[i] = drops(&src);
                source(src).into()
            }))
            .collect();
        let (sender, built) = mpsc::channel();
        let clusters = crate::city_clusters::on().then(|| crate::city_clusters::CityClusters::new(d, crate::city_clusters::Init {
            faces: Some(faces.clone()),
            draw_layout: init.draw_layout,
            look_layout: init.look_layout,
            hzb_layout: init.hzb_layout,
            cull_params: init.cull_params,
            draws: init.draw_buf,
            counters: init.counter_buf,
            indices: init.index_buf,
            vertices: init.vertex_buf,
            objects: init.objects.len() as u32,
            materials: &materials,
        }));
        let old = drop_light.then(|| {
            let texture = |binding, visibility| entry(binding, visibility, wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            });
            let textures = group_layout("city-bins-old-textures", &[0, 1, 2].map(|b| texture(b, ShaderStages::COMPUTE)));
            let mark_layout = layout("city-bins-mark-old", &[Some(&sort_layout), None, Some(&textures)]);
            let mark = kernel("mark_old", &mark_layout);
            let args = kernel("args_old", &with_args);
            let draw = group_layout("city-bins-old-draw", &[
                entry(0, ShaderStages::FRAGMENT, IDS_BINDING),
                entry(1, ShaderStages::VERTEX, storage(true)),
                entry(2, ShaderStages::VERTEX, storage(true)),
                entry(3, ShaderStages::VERTEX, storage(true)),
                texture(4, ShaderStages::FRAGMENT),
                texture(5, ShaderStages::FRAGMENT),
                texture(6, ShaderStages::FRAGMENT),
            ]);
            let old_layout = layout("City old light", &[Some(init.draw_layout), Some(init.look_layout), Some(&draw)]);
            Old { mark, args, textures, draw, layout: old_layout }
        });
        let of = classes.assign(0, &Default::default(), &Default::default(), |m| drop_light && pane(m));
        let near_words = if drop_light { size_of::<old_light::Near>() } else { 0 };
        let bins = Self {
            old,
            near: AtomicBool::new(false),
            clusters,
            device: d.clone(),
            general: init.classes.general.clone(),
            sources,
            cuts,
            layout: layout("City by material", &[Some(init.draw_layout), Some(init.look_layout), Some(&draw_layout)]),
            kernels,
            sort_layout,
            args_group,
            draw_layout,
            params,
            uniform: buffer("city-bins-params", (size_of::<Params>() + near_words) as u64, Usage::UNIFORM | Usage::COPY_DST),
            city: [init.object_buf, init.draw_buf, init.counter_buf, init.index_buf, init.vertex_buf].map(Clone::clone),
            material_class: filled("city-bins-material-class", &of),
            seals: buffer("city-bins-seals", size_of_val(&folds::seal_words(&[])) as u64, Usage::UNIFORM | Usage::COPY_DST),
            objects: init.objects.to_vec(),
            drop_light,
            table: filled("city-bins-table", &table),
            records: buffer("city-bins-records", 8 * init.objects.len() as u64, Usage::STORAGE),
            marks: buffer("city-bins-marks", 4 * marks, Usage::STORAGE | Usage::COPY_DST),
            state: buffer("city-bins-state", 4 * STATE as u64, Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC),
            seen: buffer("city-bins-seen", table_bytes, Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC),
            commands,
            targets: Mutex::new(None),
            looks: std::array::from_fn(|_| Look {
                buf: buffer("city-bins-look", 4 * STATE as u64 + table_bytes, Usage::MAP_READ | Usage::COPY_DST),
                stage: Arc::new(AtomicU8::new(FREE)),
            }),
            choice: Mutex::new(Choice {
                params,
                faces: [None, None],
                bins: (0..BINS).map(|_| None).collect(),
                kept: HashMap::new(),
                failed: HashSet::new(),
                old: vec![None; old_light::OLD_LISTS],
                lamps: HashMap::new(),
                lampless: HashSet::new(),
                weight: HashMap::new(),
                epoch: 0,
                classes,
                folded: (0, vec![]),
                edited: false,
                sender,
                built,
                triangles: 0,
                crowded: 0,
                unnamed: 0,
                unseen: [0; KINDS],
                held: [0; KINDS],
                loose: HashMap::new(),
                claim: Claim::default(),
                stale: 0,
                shelf: HashMap::new(),
                replaced: 0,
                counts: vec![0; BINS],
            }),
            frames: AtomicU64::new(0),
            materials: Arc::new(materials),
            recipe,
        };
        let faces_layout = layout("City faces", &[Some(init.draw_layout), Some(init.look_layout), init.ownership_layout]);
        let mut c = bins.choice.lock().unwrap();
        for cuts in [false, true] {
            let (faces, faces_layout) = (faces.clone(), faces_layout.clone());
            bins.build(&c, Place::Faces(usize::from(cuts)), move |d| {
                let module = pipeline_threads::module(d, Some("city-faces"), &faces);
                faces_pipeline(d, &faces_layout, &module, cuts)
            });
        }
        for i in (0..LISTS.len()).filter(|&i| bins.sources[i].is_some()) {
            bins.ask(&mut c, i, i, None, false);
        }
        if let Some(old) = &bins.old {
            for i in (0..old_light::OLD_LISTS).filter(|&i| bins.sources[i].is_some()) {
                let src = bins.sources[i].as_deref().expect("a list the city has");
                let Some(src) = old_light::old_source(src, LISTS[i].free) else { continue };
                let (layout, name) = (old.layout.clone(), LISTS[i].name);
                bins.build(&c, Place::Old(i), move |d| {
                    let label = format!("city-old-light-{name}");
                    let module = pipeline_threads::module(d, Some(&label), &src);
                    old_pipeline(d, &layout, &module, &label)
                });
            }
        }
        drop(c);
        Some(bins)
    }

    /// Runs `build` on a thread of its own and sends what it made to `begin_frame`.
    fn build(&self, c: &Choice, place: Place, build: impl FnOnce(&wgpu::Device) -> RenderPipeline + Send + 'static) {
        let (d, sender, epoch) = (self.device.clone(), c.sender.clone(), c.epoch);
        let run = move || {
            let built = pipeline_threads::detach(|| pipeline_threads::checked(&d, || Ok(build(&d)))).0;
            let _ = sender.send((place, epoch, built)); // (the renderer may be gone)
        };
        std::thread::Builder::new().name("city-bins".into()).spawn(run).expect("a thread for a shader");
    }

    /// Asks for the shader of bin `at`: list `list`'s, for one material if `known`.
    /// `near`: (`--drop-replaced-light`) the material's shader without the replaced light.
    fn ask(&self, c: &mut Choice, at: usize, list: usize, known: Option<(u32, Known)>, near: bool) {
        let (recipe, materials, layout) = (self.recipe.clone(), self.materials.clone(), self.layout.clone());
        let src = self.sources[list].clone().expect("a list the city has");
        let name = LISTS[list].name;
        let label = label_of(name, known.map(|k| k.1));
        let src = match known {
            Some((_, k)) => signature::source(&src, k, &materials).into(),
            None => src,
        };
        let (src, label): (Arc<str>, String) = if near {
            let Some(src) = old_light::near_source(&src, LISTS[list].free) else {
                // (its near faces stay with the list's whole shader)
                c.failed.extend(known.map(|k| k.0));
                return;
            };
            (src.into(), format!("{label}-near"))
        } else {
            (src, label)
        };
        c.bins[at] = Some(Bin { key: known.map(|k| k.0), pipeline: None });
        self.build(c, Place::Bin(at), move |d| {
            let module = pipeline_threads::module(d, Some(&crate::early_tests::label(&label, true)), &src);
            bin_pipeline(d, &layout, &module, &label, &recipe.rt_targets)
        });
    }

    /// Before a frame is recorded: takes in finished shaders and what earlier frames showed.
    pub(crate) fn begin_frame(&self, queue: &wgpu::Queue) {
        let mut c = self.choice.lock().unwrap();
        while let Ok((place, epoch, built)) = c.built.try_recv() {
            // (the lists' own shaders and the face passes are the same whatever the folds)
            let folded = matches!(place, Place::Lamps(_)) || matches!(place, Place::Bin(at) if at >= LISTS.len());
            if !(folded && epoch != c.epoch) {
                self.install(&mut c, queue, place, built);
            }
        }
        for look in &self.looks {
            match look.stage.load(Ordering::Acquire) {
                // (the frame that copied it was submitted before this one began)
                COPIED => {
                    look.stage.store(MAPPING, Ordering::Release);
                    let stage = look.stage.clone();
                    look.buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                        stage.store(if r.is_ok() { MAPPED } else { FREE }, Ordering::Release);
                    });
                }
                MAPPED => {
                    let words = look.buf.slice(..).get_mapped_range().ok().map(|v| bytemuck::pod_collect_to_vec::<u8, u32>(&v[..]));
                    look.buf.unmap();
                    look.stage.store(FREE, Ordering::Release);
                    if let Some(words) = words {
                        self.choose(&mut c, queue, &words);
                    }
                }
                _ => {}
            }
        }
    }

    /// (`--lamp-kinds`) The second shaders of the bins that have one, and a request for those
    /// that are worth one: the light list holds interior tubes alone this frame.
    fn lamp_bins(&self, c: &mut Choice, bins: &mut [(u64, RenderPipeline)]) {
        let all: f32 = c.weight.values().sum();
        for (at, pipeline) in bins {
            let Some(key) = c.bins[*at as usize].as_ref().and_then(|b| b.key) else { continue };
            match c.lamps.get(&key) {
                Some(Some(own)) => *pipeline = own.clone(),
                Some(None) => {}
                None => {
                    let worth = c.weight.get(&key).is_some_and(|w| *w > LAMP_SHARE * all);
                    if worth && !c.lampless.contains(&key) && c.lamps.values().filter(|p| p.is_none()).count() < AT_ONCE {
                        self.ask_lamps(c, key);
                    }
                }
            }
        }
    }

    /// Asks for material `key`'s shader with the lamp loop of interior tubes.
    fn ask_lamps(&self, c: &mut Choice, key: u32) {
        let (list, kind, class, near) = self.parts(key);
        let known = self.known(c, list, kind, class);
        let (recipe, materials, layout) = (self.recipe.clone(), self.materials.clone(), self.layout.clone());
        let src = self.sources[list].clone().expect("a list the city has");
        let (name, free) = (LISTS[list].name, LISTS[list].free);
        let own = signature::source(&src, known, &materials);
        let own = if near { old_light::near_source(&own, free) } else { Some(own) };
        let Some(src) = own.and_then(|s| crate::lamp_kinds::source(&s)) else {
            c.lampless.insert(key);
            return;
        };
        let near = if near { "-near" } else { "" };
        let label = format!("{}{near}-lamps", label_of(name, Some(known)));
        c.lamps.insert(key, None);
        self.build(c, Place::Lamps(key), move |d| {
            let module = pipeline_threads::module(d, Some(&crate::early_tests::label(&label, true)), &src);
            bin_pipeline(d, &layout, &module, &label, &recipe.rt_targets)
        });
    }

    /// The frame's bins, or nothing while the city has to be drawn by class.
    /// `classes`: the pipelines the frame would use. `tubes`: (`--lamp-kinds`) the light list
    /// holds interior tubes alone.
    /// `boxes`: (`--city-bin-folds`) the sealed boxes of the volumes this frame reads.
    pub(crate) fn begin(&self, queue: &wgpu::Queue, classes: Option<&ClassPipelines>, size: (u32, u32), tubes: bool, boxes: &[folds::SealBox]) -> Option<Frame> {
        if classes.is_none_or(|p| p.general != self.general) {
            return None;
        }
        let mut c = self.choice.lock().unwrap();
        self.refold(&mut c, queue, boxes);
        let [Some(whole), Some(cut)] = c.faces.clone() else { return None };
        let ready = |i: usize| c.bins[i].as_ref().and_then(|b| b.pipeline.clone());
        if !(0..LISTS.len()).all(|i| self.sources[i].is_none() || ready(i).is_some()) {
            return None;
        }
        let mut bins: Vec<_> = (0..BINS).filter_map(|i| Some((i as u64, ready(i)?))).collect();
        if tubes {
            self.lamp_bins(&mut c, &mut bins);
        }
        // near shaders only with every old-light shader that makes up for them
        let old = (0..old_light::NEAR_LISTS).all(|i| self.sources[i].is_none() || c.old[i].is_some());
        let near = self.old.is_some() && old && self.near.load(Ordering::Relaxed);
        let mut targets = self.targets.lock().unwrap();
        if targets.as_ref().is_none_or(|t| t.size != size) {
            *targets = Some(Arc::new(self.make_targets(size)));
            (c.params.width, c.params.height) = size;
            queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&c.params));
        }
        let surfaces = u32::from(surfaces::on());
        if c.params.surfaces != surfaces {
            c.params.surfaces = surfaces;
            queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&c.params));
        }
        drop(c);
        self.frames.fetch_add(1, Ordering::Relaxed);
        Some(Frame { targets: targets.clone()?, faces: [whole, cut], bins, near })
    }

    /// (`--drop-replaced-light`) before `begin`: `near`, the eye and the porch lamp, or none
    /// where no triangle may be near this frame.
    pub(crate) fn set_near(&self, queue: &wgpu::Queue, near: Option<old_light::Near>) {
        if self.old.is_none() {
            return;
        }
        let (ready, special) = {
            let c = self.choice.lock().unwrap();
            let made = |i: usize| self.sources[i].is_none() || c.old[i].is_some();
            ((0..old_light::NEAR_LISTS).all(made), made(old_light::SPECIAL))
        };
        // (without the special list's old-light shader its triangles keep their whole one)
        let near = near.filter(|_| ready).map(|mut n| {
            if !special { n.lists[0] = old_light::last_list(1); }
            n
        });
        self.near.store(near.is_some(), Ordering::Relaxed);
        queue.write_buffer(&self.uniform, size_of::<Params>() as u64, bytemuck::bytes_of(&near.unwrap_or_default()));
    }

    /// (`--drop-replaced-light`) After the composite: the old light it did not replace, added
    /// to `hdr`. `kept`, `a`, `c`: the composite's target and the G-buffer's A and C. `groups`
    /// binds the city's groups 0 and 1. After `sort`, whose record of the objects it uses.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn old_light(&self, enc: &mut wgpu::CommandEncoder, frame: &Frame,
        hdr: &TextureView, depth: &TextureView, [kept, a, c]: [&TextureView; 3],
        groups: impl FnOnce(&mut wgpu::RenderPass<'_>)) {
        let Some(old) = self.old.as_ref().filter(|_| frame.near) else { return };
        let pipelines = self.choice.lock().unwrap().old.clone();
        let d = &self.device;
        let t = &frame.targets;
        let textures = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("city-bins-old-textures"),
            layout: &old.textures,
            entries: &[kept, a, c].into_iter().enumerate()
                .map(|(i, v)| wgpu::BindGroupEntry { binding: i as u32, resource: wgpu::BindingResource::TextureView(v) })
                .collect::<Vec<_>>(),
        });
        enc.clear_buffer(&self.state, FRAME_CLEAR.start, Some(FRAME_CLEAR.end - FRAME_CLEAR.start));
        enc.clear_buffer(&self.marks, 0, None);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("city-bins-old"), timestamp_writes: None });
            pass.set_bind_group(0, &t.sort, &[]);
            pass.set_bind_group(2, &textures, &[]);
            pass.set_pipeline(&old.mark);
            pass.dispatch_workgroups(t.size.0.div_ceil(8), t.size.1.div_ceil(8), 1);
            pass.set_pipeline(&old.args);
            pass.set_bind_group(1, &self.args_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("city-bins-old-scatter"), timestamp_writes: None });
            pass.set_bind_group(0, &t.sort, &[]);
            pass.set_pipeline(&self.kernels.scatter);
            pass.dispatch_workgroups_indirect(&self.commands, DISPATCH);
        }
        let [_, _, _, indices, vertices] = self.city.each_ref().map(|b| b.as_entire_binding());
        let draw = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("city-bins-old-draw"),
            layout: &old.draw,
            entries: &[
                wgpu::BindingResource::TextureView(&t.ids),
                t.entries.as_entire_binding(),
                indices,
                vertices,
                wgpu::BindingResource::TextureView(kept),
                wgpu::BindingResource::TextureView(a),
                wgpu::BindingResource::TextureView(c),
            ].into_iter().enumerate()
                .map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource })
                .collect::<Vec<_>>(),
        });
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("city-old-light"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: hdr,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        groups(&mut pass);
        pass.set_bind_group(2, &draw, &[]);
        for (list, pipeline) in pipelines.iter().enumerate() {
            if let Some(p) = pipeline {
                pass.set_pipeline(p);
                pass.draw_indirect(&self.commands, 16 * list as u64);
            }
        }
    }

    /// Takes a finished shader in, and sends its material's faces to it.
    fn install(&self, c: &mut Choice, queue: &wgpu::Queue, place: Place, built: anyhow::Result<RenderPipeline>) {
        let pipeline = match built {
            Ok(p) => p,
            Err(e) => {
                if let Place::Lamps(key) = place {
                    eprintln!("--lamp-kinds: a material's second shader did not build, it keeps its first: {e:#}");
                    c.lamps.remove(&key);
                    c.lampless.insert(key);
                    return;
                }
                let Place::Bin(at) = place else {
                    match place {
                        Place::Old(list) => eprintln!("--drop-replaced-light: the old light of {} did not build, no triangle is near: {e:#}", LISTS[list].name),
                        _ => eprintln!("city bins: the face pass did not build, the city stays drawn by class: {e:#}"),
                    }
                    return;
                };
                match c.bins[at].as_ref().and_then(|b| b.key) {
                    Some(key) => {
                        eprintln!("city bins: a material's shader did not build, its faces keep their class's: {e:#}");
                        c.failed.insert(key);
                        c.bins[at] = None;
                    }
                    None => eprintln!("city bins: the shader of {} did not build, the city stays drawn by class: {e:#}", LISTS[at].name),
                }
                return;
            }
        };
        let at = match place {
            Place::Old(list) => {
                c.old[list] = Some(pipeline);
                return;
            }
            Place::Faces(cuts) => {
                c.faces[cuts] = Some(pipeline);
                return;
            }
            Place::Lamps(key) => {
                c.lamps.insert(key, Some(pipeline));
                return;
            }
            Place::Bin(at) => at,
        };
        let Some(bin) = c.bins[at].as_mut() else { return };
        bin.pipeline = Some(pipeline.clone());
        if let Some(key) = bin.key {
            c.kept.insert(key, pipeline);
            self.send(queue, key, at);
        }
    }

    /// From this frame on, the faces of material `key` go to bin `at`.
    fn send(&self, queue: &wgpu::Queue, key: u32, at: usize) {
        queue.write_buffer(&self.table, 4 * u64::from(key), bytemuck::bytes_of(&(at as u32)));
    }

    /// The list, kind class and material class of a place in `table`, and whether it is a
    /// near triangle's (the second half).
    fn parts(&self, key: u32) -> (usize, usize, usize, bool) {
        let (key, materials) = (key as usize, self.params.materials as usize);
        let half = LISTS.len() * KINDS * materials;
        let (near, key) = (key >= half, key % half);
        (key / materials / KINDS, key / materials % KINDS, key % materials, near)
    }

    /// `key`, a place in `table`, with another kind class.
    fn with_class(&self, key: u32, class: usize) -> u32 {
        let materials = self.params.materials;
        key - self.parts(key).1 as u32 * materials + class as u32 * materials
    }

    /// Gives `kind` (a kind word + 1) a class if it has none: a free one, or that of a kind that
    /// left the screen. The places in `table` hang on a class, so its old kind's go first.
    fn meet(&self, c: &mut Choice, queue: &wgpu::Queue, kind: u32) {
        if kind == 0 || c.params.kinds.contains(&kind) {
            return;
        }
        let Some(class) = class_for(&c.params.kinds, &c.unseen, self.busy(c)) else { return };
        self.give(c, queue, class, kind);
    }

    /// The classes with a shader under way: it is for the kind the class has now.
    fn busy(&self, c: &Choice) -> u32 {
        let under_way = c.bins.iter().flatten().filter(|b| b.pipeline.is_none()).filter_map(|b| b.key);
        under_way.chain(c.lamps.iter().filter(|(_, p)| p.is_none()).map(|(k, _)| *k)).fold(0, |busy, key| busy | 1 << self.parts(key).1)
    }

    /// `class` is `kind`'s from now on; the kind it had, if any, gives it up.
    fn give(&self, c: &mut Choice, queue: &wgpu::Queue, class: usize, kind: u32) {
        if c.params.kinds[class] != 0 {
            self.leave(c, queue, class);
        }
        c.params.kinds[class] = kind;
        c.unseen[class] = 0;
        c.held[class] = 0;
        c.loose.remove(&kind);
        let back: Vec<_> = c.shelf.keys().filter(|(k, _)| *k == kind).copied().collect();
        for at in back {
            let pipeline = c.shelf.remove(&at).expect("a key of the shelf");
            c.kept.insert(self.with_class(at.1, class), pipeline);
        }
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&c.params));
    }

    /// The kind of `class` gives it up: its faces go back to their lists' bins, its shaders to the shelf.
    fn leave(&self, c: &mut Choice, queue: &wgpu::Queue, class: usize) {
        let of = |key: &u32| self.parts(*key).1 == class;
        for at in LISTS.len()..BINS {
            if let Some(key) = c.bins[at].as_ref().and_then(|b| b.key).filter(|k| of(k)) {
                self.send(queue, key, self.parts(key).0);
                c.bins[at] = None;
            }
        }
        let kind = c.params.kinds[class];
        let gone: Vec<u32> = c.kept.keys().filter(|k| of(k)).copied().collect();
        for key in gone {
            let pipeline = c.kept.remove(&key).expect("a key of the shaders");
            c.shelf.insert((kind, self.with_class(key, 0)), pipeline);
        }
        c.failed.retain(|k| !of(k));
        c.lampless.retain(|k| !of(k));
        c.lamps.retain(|k, _| !of(k));
        c.weight.retain(|k, _| !of(k));
        // (`seen` counts from one look to the next)
        c.stale = 1 + self.looks.iter().filter(|l| l.stage.load(Ordering::Acquire) != FREE).count();
        c.replaced += 1;
    }

    /// `words`: a look at the last frames. Gives the materials worth it a bin of their own.
    fn choose(&self, c: &mut Choice, queue: &wgpu::Queue, words: &[u32]) {
        if c.stale > 0 {
            c.stale -= 1;
            return;
        }
        let (state, seen) = words.split_at(STATE);
        let mut shown = [false; KINDS];
        seen.iter().enumerate().filter(|(_, n)| **n > 0).for_each(|(key, _)| shown[self.parts(key as u32).1] = true);
        for (unseen, shown) in c.unseen.iter_mut().zip(shown) {
            *unseen = if shown { 0 } else { unseen.saturating_add(1) };
        }
        (c.triangles, c.crowded, c.unnamed) = (state[2], state[3], state[4]);
        c.held.iter_mut().for_each(|h| *h = h.saturating_add(1));
        self.meet(c, queue, state[4]);
        c.counts.copy_from_slice(&state[HEAD..HEAD + BINS]);
        tally(words, &mut c.weight, &mut c.loose);
        if crate::settled_uniforms::on() {
            crate::settled_uniforms::pixels(self.pixels(c));
        }
        // (a class that changed just now: these counts are of before)
        if c.stale == 0 {
            let mut cover = [0.0f32; KINDS];
            c.weight.iter().for_each(|(&key, &w)| cover[self.parts(key).1] += w);
            let loose = c.loose.iter().map(|(&k, &w)| (k, w)).max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
            let (all, busy) = (cover.iter().sum(), self.busy(c));
            if let Some(class) = c.claim.look(&c.params.kinds, &cover, &c.held, loose, all, busy, claim_wait()) {
                let (kind, _) = loose.expect("a claim is for a kind");
                self.give(c, queue, class, kind);
            }
        }
        let all: f32 = c.weight.values().sum();
        // (`--city-bin-folds`) a record of its own that draws little goes back to its class
        let mut drawn: HashMap<usize, f32> = HashMap::new();
        for (&key, &w) in &c.weight {
            let class = self.parts(key).2;
            if c.classes.folds[class] & folds::MATERIAL != 0 {
                *drawn.entry(c.classes.one[class]).or_default() += w;
            }
        }
        let little: Vec<usize> = drawn.into_iter().filter(|(_, w)| *w < folds::OWN_SHARE * all).map(|(r, _)| r).collect();
        if !little.is_empty() {
            c.classes.demoted.extend(little);
            self.write_classes(c, queue);
        }
        let has = |key: u32| c.failed.contains(&key) || c.bins.iter().flatten().any(|b| b.key == Some(key));
        // (kind class 0: a kind without a class, or none yet)
        let never = c.classes.never();
        let named = |key: u32| self.parts(key).1 != 0 && Some(self.parts(key).2 as u32) != never;
        let mut wanted: Vec<_> = c.weight.iter().filter(|(k, w)| **w > SHARE * all && named(**k) && !has(**k)).map(|(k, w)| (*k, *w)).collect();
        wanted.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        for (key, _) in wanted {
            let (list, kind, class, near) = self.parts(key);
            let known = self.known(c, list, kind, class);
            let kept = c.kept.get(&key).cloned();
            if kept.is_none() && c.building() >= AT_ONCE {
                break;
            }
            let Some(at) = c.room() else { break };
            if let Some(old) = c.bins[at].as_ref().and_then(|b| b.key) {
                self.send(queue, old, self.parts(old).0);
                c.bins[at] = None; // (`ask` may find nothing to build)
            }
            match kept {
                Some(pipeline) => {
                    c.bins[at] = Some(Bin { key: Some(key), pipeline: Some(pipeline) });
                    self.send(queue, key, at);
                }
                None => self.ask(c, at, list, Some((key, known)), near),
            }
        }
    }

    /// The pixels each bin's shader draws now, by its label: what `settled_uniforms` orders the
    /// builds by. A look samples one pixel in 64 for [`LOOK_EVERY`] frames and half of the last
    /// count stays, so a weight is about half the pixels.
    fn pixels(&self, c: &Choice) -> Vec<(String, u64)> {
        let label = |key: u32| {
            let (list, kind, class, near) = self.parts(key);
            let known = self.known(c, list, kind, class);
            let lamps = c.lamps.get(&key).is_some_and(Option::is_some);
            format!("{}{}{}", label_of(LISTS[list].name, Some(known)), if near { "-near" } else { "" }, if lamps { "-lamps" } else { "" })
        };
        let mut pixels: HashMap<String, u64> = HashMap::new();
        for bin in c.bins.iter().enumerate().filter_map(|(at, b)| Some((at, b.as_ref()?))) {
            let name = match bin.1.key {
                Some(key) => label(key),
                None => label_of(LISTS[bin.0].name, None),
            };
            pixels.insert(name, 0);
        }
        for (&key, &weight) in &c.weight {
            let own = c.bins.iter().flatten().any(|b| b.key == Some(key) && b.pipeline.is_some());
            let name = if own { label(key) } else { label_of(LISTS[self.parts(key).0].name, None) };
            *pixels.entry(name).or_default() += (2.0 * weight) as u64;
        }
        pixels.into_iter().collect()
    }

    /// What the bin of list `list`, kind class `kind` and material class `class` is made for.
    /// A list no volume reaches has no volume code (`look::volume_free`): nothing to seal there,
    /// and a seal written in would be another picture.
    fn known(&self, c: &Choice, list: usize, kind: usize, class: usize) -> Known {
        let unsealed = if LISTS[list].free && self.recipe.volume_classes { !folds::SEALED } else { !0 };
        Known { kind: c.params.kinds[kind].wrapping_sub(1), record: c.classes.one[class], folds: c.classes.folds[class] & unsealed }
    }

    /// (`--city-bin-folds`) Brings `material_class` and the sealed boxes up to what this frame
    /// knows, before anything of it is recorded. Other bits make every shader of a bin another
    /// one: they all start again.
    fn refold(&self, c: &mut Choice, queue: &wgpu::Queue, boxes: &[folds::SealBox]) {
        // (made without the switch: no numbers to fold with)
        if c.classes.never().is_none() {
            return;
        }
        let bits = folds::bits();
        let boxes = if bits & folds::SEALED != 0 { boxes.to_vec() } else { vec![] };
        if !c.edited && c.folded.0 == bits && c.folded.1 == boxes {
            return;
        }
        if c.folded.0 != bits {
            c.epoch += 1;
            for at in LISTS.len()..BINS {
                if let Some(key) = c.bins[at].as_ref().and_then(|b| b.key) {
                    self.send(queue, key, self.parts(key).0);
                    c.bins[at] = None;
                }
            }
            (c.kept, c.shelf, c.lamps) = Default::default();
            c.failed.clear();
            c.lampless.clear();
            c.weight.clear();
            c.stale = 1 + self.looks.iter().filter(|l| l.stage.load(Ordering::Acquire) != FREE).count();
            queue.write_buffer(&self.seals, 0, bytemuck::cast_slice(&folds::seal_words(&[])));
        }
        c.folded = (bits, boxes);
        c.edited = false;
        self.write_classes(c, queue);
        queue.write_buffer(&self.seals, 0, bytemuck::cast_slice(&folds::seal_words(&c.folded.1)));
        c.params.folds = bits;
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&c.params));
    }

    fn write_classes(&self, c: &mut Choice, queue: &wgpu::Queue) {
        let (sealable, station) = folds::reached(&self.objects, &c.folded.1);
        let drop_light = self.drop_light;
        let of = c.classes.assign(c.folded.0, &sealable, &station, |m| drop_light && pane(m));
        queue.write_buffer(&self.material_class, 0, bytemuck::cast_slice(&of));
    }

    /// Records written while the game runs (`Renderer::write_materials`): one whose whole numbers
    /// are another's now goes to that class, or to its list's whole shader, from this frame on.
    pub(crate) fn materials_edited(&self, queue: &wgpu::Queue, rows: &[(u32, GpuMaterial)]) {
        let mut c = self.choice.lock().unwrap();
        rows.iter().for_each(|(row, m)| c.classes.edit(*row as usize, *m));
        self.write_classes(&mut c, queue);
    }

    /// The table of `cc0_mats` was written (cc0.rs `finish`): which records carry a tag.
    pub(crate) fn tags_written(&self, queue: &wgpu::Queue, mats: &[[f32; 4]]) {
        let mut c = self.choice.lock().unwrap();
        for (record, untagged) in c.classes.untagged.iter_mut().enumerate() {
            *untagged = mats.get(record * crate::cc0::MAT_VEC4 + 1).is_none_or(|v| folds::untagged(v[3]));
        }
        self.write_classes(&mut c, queue);
    }

    fn make_targets(&self, size: (u32, u32)) -> Targets {
        let d = &self.device;
        let ids = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("city-faces"),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: IDS,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING
                | if cfg!(test) { wgpu::TextureUsages::COPY_SRC } else { wgpu::TextureUsages::empty() },
            view_formats: &[],
        });
        let ids = ids.create_view(&Default::default());
        // A triangle on screen has a pixel, so there are no more triangles than pixels.
        let pixels = u64::from(size.0) * u64::from(size.1);
        let buffer = |label: &str, size: u64, usage| {
            d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let triangles = buffer("city-bins-triangles", 8 * pixels, Usage::STORAGE);
        let entries = buffer("city-bins-entries", 16 * pixels, Usage::STORAGE);
        let bind = |label, layout, resources: &[wgpu::BindingResource<'_>]| {
            let entries: Vec<_> = resources.iter().enumerate()
                .map(|(i, r)| wgpu::BindGroupEntry { binding: i as u32, resource: r.clone() })
                .collect();
            d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
        };
        let [objects, draws, counters, indices, vertices] = self.city.each_ref().map(|b| b.as_entire_binding());
        let sort = bind("city-bins-sort", &self.sort_layout, &[
            self.uniform.as_entire_binding(),
            objects,
            draws,
            counters,
            indices.clone(),
            vertices.clone(),
            self.material_class.as_entire_binding(),
            self.table.as_entire_binding(),
            wgpu::BindingResource::TextureView(&ids),
            self.records.as_entire_binding(),
            self.marks.as_entire_binding(),
            self.state.as_entire_binding(),
            triangles.as_entire_binding(),
            entries.as_entire_binding(),
            self.seen.as_entire_binding(),
            self.seals.as_entire_binding(),
        ]);
        let draw = bind("city-bins-draw", &self.draw_layout, &[
            wgpu::BindingResource::TextureView(&ids),
            entries.as_entire_binding(),
            indices,
            vertices,
        ]);
        Targets { size, ids, entries, sort, draw, bytes: 32 * pixels }
    }

    /// The early or late lists: whether their shader can drop fragments, region of the draw
    /// buffer, word of the counters.
    pub(crate) fn lists(&self, late: bool) -> impl Iterator<Item = (bool, u64, u64)> {
        let late = usize::from(late);
        LISTS.iter().zip(self.cuts).filter(|(l, _)| listed(&self.recipe, l))
            .map(move |(l, cuts)| (cuts, u64::from(l.regions[late]), u64::from(l.words[late])))
    }

    /// The lists to draw again after `draw`, early and late, with their class's own shader:
    /// what it can drop has no face in the bins. The rest lies on its own depth.
    pub(crate) fn again<'a>(&self, classes: &'a ClassPipelines) -> impl Iterator<Item = (&'a RenderPipeline, u64, u64)> {
        LISTS.iter().zip(self.cuts).filter(|(_, cuts)| *cuts).filter_map(|(l, _)| Some((l, own(l, classes)?)))
            .flat_map(|(l, p)| [0, 1].map(|late| (p, u64::from(l.regions[late]), u64::from(l.words[late]))))
    }

    /// Step 1's pass: the caller draws the early or the late lists (`Frame::faces`).
    pub(crate) fn faces<'e>(&self, enc: &'e mut wgpu::CommandEncoder, frame: &Frame, depth: &TextureView, late: bool, tsw: Option<(&wgpu::QuerySet, u32)>) -> wgpu::RenderPass<'e> {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(if late { "city-faces-late" } else { "city-faces" }),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &frame.targets.ids,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: if late { wgpu::LoadOp::Load } else { wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT) },
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations {
                    load: if late { wgpu::LoadOp::Load } else { wgpu::LoadOp::Clear(0.0) },
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: tsw.map(|(query_set, slot)| wgpu::RenderPassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(slot),
                end_of_pass_write_index: Some(slot + 1),
            }),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass
    }

    /// Between the two steps. `most`: the most commands any of the lists was drawn with.
    pub(crate) fn sort(&self, enc: &mut wgpu::CommandEncoder, frame: &Frame, most: u32) {
        let t = &frame.targets;
        enc.clear_buffer(&self.state, FRAME_CLEAR.start, Some(FRAME_CLEAR.end - FRAME_CLEAR.start));
        enc.clear_buffer(&self.marks, 0, None);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("city-bins"), timestamp_writes: None });
            pass.set_bind_group(0, &t.sort, &[]);
            pass.set_pipeline(&self.kernels.record);
            pass.dispatch_workgroups(most.min(self.params.object_count).div_ceil(64), self.params.lists.len() as u32, 1);
            pass.set_pipeline(&self.kernels.mark);
            pass.dispatch_workgroups(t.size.0.div_ceil(8), t.size.1.div_ceil(8), 1);
            pass.set_pipeline(&self.kernels.args);
            pass.set_bind_group(1, &self.args_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        {
            // (a pass of its own: `args` wrote the buffer this dispatch reads)
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("city-bins-scatter"), timestamp_writes: None });
            pass.set_bind_group(0, &t.sort, &[]);
            pass.set_pipeline(&self.kernels.scatter);
            pass.dispatch_workgroups_indirect(&self.commands, DISPATCH);
        }
        if self.frames.load(Ordering::Relaxed).is_multiple_of(LOOK_EVERY)
            && let Some(look) = self.looks.iter().find(|r| r.stage.load(Ordering::Acquire) == FREE)
        {
            enc.copy_buffer_to_buffer(&self.state, 0, &look.buf, 0, self.state.size());
            enc.copy_buffer_to_buffer(&self.seen, 0, &look.buf, self.state.size(), self.seen.size());
            enc.clear_buffer(&self.seen, 0, None);
            enc.clear_buffer(&self.state, LOOK_CLEAR.start, Some(LOOK_CLEAR.end - LOOK_CLEAR.start));
            look.stage.store(COPIED, Ordering::Release);
        }
    }

    /// Step 2, in the city's G-buffer pass with groups 0 and 1 bound. Leaves its own group 2.
    pub(crate) fn draw(&self, pass: &mut wgpu::RenderPass<'_>, frame: &Frame) {
        pass.set_bind_group(2, &frame.targets.draw, &[]);
        for (bin, pipeline) in &frame.bins {
            pass.set_pipeline(pipeline);
            pass.draw_indirect(&self.commands, 16 * bin);
        }
    }

    /// The last frame's faces.
    #[cfg(test)]
    pub(crate) fn ids_texture(&self) -> wgpu::Texture {
        self.targets.lock().unwrap().as_ref().expect("a frame by bins").ids.texture().clone()
    }

    fn status(&self) -> serde_json::Value {
        let c = self.choice.lock().unwrap();
        let all: f32 = c.weight.values().sum();
        let own: f32 = c.bins.iter().flatten().filter(|b| b.pipeline.is_some()).filter_map(|b| c.weight.get(&b.key?)).sum();
        let targets = self.targets.lock().unwrap().as_ref().map_or(0, |t| t.bytes);
        serde_json::json!({
            "frames": self.frames.load(Ordering::Relaxed),
            "shaders": c.bins.iter().flatten().filter(|b| b.pipeline.is_some()).count(),
            "lamp_shaders": c.lamps.values().filter(|p| p.is_some()).count(),
            "lamp_building": c.lamps.values().filter(|p| p.is_none()).count(),
            "lamp_failed": c.lampless.len(),
            "building": c.building() + c.faces.iter().filter(|p| p.is_none()).count(),
            "failed": c.failed.len(),
            "kinds": c.params.kinds.iter().filter(|k| **k != 0).count(),
            "kinds_without_a_class": u32::from(c.unnamed != 0),
            "kinds_replaced": c.replaced,
            "shaders_on_the_shelf": c.shelf.len(),
            "surfaces": c.params.surfaces,
            "surface_classes": c.params.kinds.iter().filter(|k| **k != 0 && surfaces::split(**k - 1).1.is_some()).count(),
            "triangles_on_screen": c.triangles,
            "objects_without_marks": c.crowded,
            "folded_classes": c.classes.folded(), "sealed_boxes": c.folded.1.len(),
            "materials_on_screen": c.weight.len(),
            "pixels_with_their_materials_shader": if all > 0.0 { own / all } else { 0.0 },
            "triangles_by_bin": c.counts,
            "bytes": targets + self.marks.size() + self.records.size(),
        })
    }
}

/// Words with a bit for every triangle the objects can draw. What streams in has its indices
/// in the rest of the index buffer. (Only terrain and authored detail
/// have a coarse index range: elsewhere its fields hold other things.)
fn mark_words(objects: &[GpuObject], indices: u64) -> u64 {
    let words = |indices: u64| indices.div_ceil(96);
    let most = |o: &GpuObject| match o.lod_role {
        crate::scene::LOD_TERRAIN | crate::scene::LOD_AUTHORED_DETAIL => o.index_count.max(o.far_index_count),
        _ => o.index_count,
    };
    objects.iter().map(|o| words(u64::from(most(o)))).sum::<u64>() + words(indices) + objects.len() as u64
}

/// The class's G-buffer shader `src` for the triangles of a bin (`city_bins/draw.wgsl`).
pub(crate) fn source(src: String) -> String {
    // (for its `vs_body` and the `@invariant` position)
    let src = crate::city_solid::source(src, false);
    const POSITION: &str = "struct VOut {\n    @builtin(position) @invariant clip: vec4<f32>,";
    const ENTRY: &str = "fn fs_rtg(in: VOut) -> RtgOut {";
    assert!(src.matches(POSITION).count() == 1 && src.matches(ENTRY).count() == 1, "the city's G-buffer shader has another form");
    let src = src
        .replacen(POSITION, &format!("{POSITION}\n    @location(15) @interpolate(flat) bin_triangle: u32,"), 1)
        .replacen(ENTRY, &format!("{ENTRY}\n    if (!bin_owns(in.object, in.bin_triangle, in.clip.xy)) {{ discard; }}"), 1);
    src + "\n" + crate::wgsl!("city_bins/draw.wgsl")
}

/// The general class's shader `src` with step 1's fragment entry. `owned`:
/// Nanite says which of its faces own a pixel.
pub(crate) fn faces_source(src: String, owned: bool) -> String {
    const WHOLE: &str = FACES[0];
    const CUT: &str = FACES[1];
    let src = if owned { crate::cluster_draw::raster::ownership::source(src) } else { format!("enable primitive_index;\n{src}") };
    let test = if owned { "!nanite_owns_fragment(in.object, triangle, in.clip.xy) || " } else { "" };
    let keep = if owned { "    if (!nanite_owns_fragment(in.object, triangle, in.clip.xy)) { discard; }\n" } else { "" };
    format!(
        r#"{}
// (`--city-bins`; city_bins.rs) the face that wins the pixel
@fragment
fn {WHOLE}(in: SolidOut, @builtin(primitive_index) triangle: u32) -> @location(0) vec2<u32> {{
{keep}    return vec2<u32>(in.object + 1u, triangle);
}}
// The same for a class that can drop fragments, unless its material can have holes.
@fragment
fn {CUT}(in: SolidOut, @builtin(primitive_index) triangle: u32) -> @location(0) vec2<u32> {{
    let holes = (materials[in.material].flags & {mask}u) != 0u || materials[in.material].emissive.w < 0.0;
    if ({test}holes) {{ discard; }}
    return vec2<u32>(in.object + 1u, triangle);
}}
"#,
        crate::city_solid::source(src, owned),
        mask = crate::authored::F_ALPHA_MASK,
    )
}

const FACES: [&str; 2] = ["fs_faces", "fs_faces_cut"];

/// Whether a class's shader can drop fragments.
pub(crate) fn drops(src: &str) -> bool {
    src.lines().any(|l| l.split("//").next().unwrap().contains("discard"))
}

fn faces_pipeline(d: &wgpu::Device, layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, cuts: bool) -> RenderPipeline {
    d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("city-faces"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(crate::city_solid::VERTEX),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<crate::Vertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &crate::live_game::ATTRS,
            })],
        },
        primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: crate::DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Greater),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState { module, entry_point: Some(FACES[usize::from(cuts)]), compilation_options: Default::default(), targets: &[Some(IDS.into())] }),
        multiview_mask: None,
        cache: None,
    })
}

fn bin_pipeline(d: &wgpu::Device, layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, label: &str, rt_targets: &[wgpu::TextureFormat]) -> RenderPipeline {
    let targets: Vec<_> = std::iter::once(look::HDR_FORMAT).chain(rt_targets.iter().copied()).map(|f| Some(f.into())).collect();
    d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState { module, entry_point: Some("vs_bin"), compilation_options: Default::default(), buffers: &[] },
        primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
        // Step 1 wrote the depth. The test only spares the hidden pixels of these triangles,
        // with some play for a position rounded differently; `bin_owns` decides.
        depth_stencil: Some(wgpu::DepthStencilState {
            format: crate::DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: Default::default(),
            bias: wgpu::DepthBiasState { constant: -crate::city_solid::BIAS.constant, slope_scale: 0.0, clamp: 0.0 },
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState { module, entry_point: Some("fs_rtg"), compilation_options: Default::default(), targets: &targets }),
        multiview_mask: None,
        cache: None,
    })
}

/// (`--drop-replaced-light`) a list's old-light-only shader: the bins' triangles and depth
/// test, added to the colour.
fn old_pipeline(d: &wgpu::Device, layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, label: &str) -> RenderPipeline {
    let add = wgpu::BlendState {
        color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
        alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
    };
    d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState { module, entry_point: Some("vs_bin"), compilation_options: Default::default(), buffers: &[] },
        primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: crate::DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: Default::default(),
            bias: wgpu::DepthBiasState { constant: -crate::city_solid::BIAS.constant, slope_scale: 0.0, clamp: 0.0 },
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState { module, entry_point: Some("fs_old"), compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState { format: look::HDR_FORMAT, blend: Some(add), write_mask: wgpu::ColorWrites::ALL })] }),
        multiview_mask: None,
        cache: None,
    })
}

impl crate::Renderer {
    /// (`--drop-replaced-light`) what of it is built; `null` without it
    pub fn drop_replaced_light_status(&self) -> serde_json::Value {
        self.city_bins.as_ref().filter(|b| b.old.is_some()).map_or(serde_json::Value::Null, |b| {
            let c = b.choice.lock().unwrap();
            serde_json::json!({
                "near_this_frame": b.near.load(Ordering::Relaxed),
                "old_light_shaders": c.old.iter().filter(|p| p.is_some()).count(),
                "composite_says_kept": self.rt_composite.as_ref().is_some_and(|c| c.says_kept()),
            })
        })
    }

    /// (`--city-bins`) what the bins did so far; `null` without them
    pub fn city_bins_status(&self) -> serde_json::Value {
        self.city_bins.as_ref().map_or(serde_json::Value::Null, CityBins::status)
    }
}
