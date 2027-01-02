//! `--glass-by-material`: plain window glass runs a shader made for it.
//!
//! The city's see-through pass has one shader for all its panes, with everything any of them
//! can have: glowing rails, signs, textured sheets, a kit's palette. Each fragment pays for all
//! of it in memory traffic. Nearly every pane is plain glass (1,825 of San Francisco's 1,833),
//! and a shader that knows this does the same sums in about half the time.
//!
//! Panes blend, so they cannot be sorted by shader, and the one in front has to be drawn last.
//! The cull's list has them in the order its threads came in. Here every pane has a place of its
//! own instead, farthest from the eye first (`order.rs`):
//!
//! 1. The CPU keeps the records of the objects that can be see-through, numbers the panes and
//!    sorts them for the frame's eye.
//! 2. After the late cull a small kernel (`glass_runs.wgsl`) moves each command of the list to
//!    its pane's place. The other places stay empty and draw nothing.
//! 3. The pass goes through the places in order. Neighbours of one shader are one draw call.
//!
//! An object's own triangles keep their order: a bottle's two sides, or panes of one object that
//! hide each other, cannot be sorted.
//!
//! What the CPU cannot be sure of keeps the general shader: a record written in the last frames
//! or by a staged copy, and a kit's panes, whose material hangs on the vertex. The list is
//! drawn as before wherever its pipeline differs from the initial one. While the plain shader
//! builds, clustered scenes keep the sorted places and shade them with the general shader.
//!
//! (`--sealed-rooms`, `sealed_rooms.rs`) A plain pane of a `Model` object whose box lies wholly
//! in a room that seals sun and sky takes a third shader.
use crate::authored::{ArenaBase, F_BLEND, F_GLASS, F_THIN_GLASS, F_UV0_MAPS, F_VERTEX_COLOUR};
use crate::draw_ranges::VOLATILE_FRAMES;
use crate::interior_volumes::InteriorVolume;
use crate::live_game::CityRecipe;
use crate::scene::{BLEND_BIT, ObjectKind, Vertex};
use crate::{DRAW_ARGS_BYTES, GpuMaterial, GpuObject, look, pipeline_threads};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use wgpu::{BufferUsages as Usage, RenderPipeline};

#[cfg(test)]
mod gpu_tests;
mod order;
pub(crate) mod submission;
#[cfg(test)]
mod tests;

pub const SWITCHES: [&str; 2] = ["--glass-by-material", "--no-glass-by-material"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// Whether the command line asks for it (off).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    #[cfg(test)]
    if let Some(asked) = ASKED.get() {
        return asked;
    }
    *ON.get_or_init(|| requested(std::env::args()))
}

#[cfg(test)]
thread_local! {
    pub(crate) static ASKED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The kinds of object plain glass comes in.
const KINDS: [ObjectKind; 3] = [ObjectKind::Model, ObjectKind::Landmark, ObjectKind::LandmarkNoShadow];
/// What a plain pane's material says for sure, and what it may say or not.
const HAS: u32 = F_BLEND | F_GLASS;
const MAY: u32 = F_VERTEX_COLOUR | F_THIN_GLASS | F_UV0_MAPS;

/// Whether the plain shader knows all of `m`: the fields it does not read have these values.
pub(crate) fn plain(m: &GpuMaterial) -> bool {
    m.flags & !MAY == HAS && m.emissive[..3] == [0.0; 3] && m.rough_flatten == 0.0
}

/// The see-through pass's shader `src` for plain panes alone. The vertex stage stays, so every
/// position does.
pub(crate) fn source(src: &str) -> String {
    let [first, others @ ..] = KINDS.map(|k| k as u32 | BLEND_BIT);
    let others: String = others.map(|k| format!("    if (o.kind == {k}u) {{ kind = {k}u; }}\n")).concat();
    format!(
        "{}\n// (`--glass-by-material`; glass_runs.rs) what every plain pane shares\n\
         fn bin_object(i: u32) -> Object {{\n    var o = objects[i];\n    var kind = {first}u;\n{others}    o.kind = kind;\n    return o;\n}}\n\
         fn bin_material(i: u32) -> Material {{\n    let m = materials[i];\n    \
         return Material(m.base, vec4<f32>(0.0, 0.0, 0.0, m.emissive.w), m.params, m.layer, (m.flags & {MAY}u) | {HAS}u, 0.0, m.thin_absorption);\n}}\n",
        crate::city_bins::signature::fragment_reads(src),
    )
}

/// Only oriented boxes survive the upload. The model's object-table
/// finish write commits them after the last vertex and index copy.
struct PendingShapes {
    bytes: usize,
    rows: Vec<(usize, order::Shape)>,
}

/// The see-through objects as the GPU's table has them.
struct Panes {
    /// The table's first object that can be see-through; `objects` starts there.
    first: usize,
    objects: Vec<GpuObject>,
    /// By material record: whether its glass is plain.
    plain: Vec<bool>,
    /// The panes, and the last frame in which the GPU may not have their record yet.
    places: BTreeMap<u32, u32>,
    /// `places` has other objects than the GPU knows.
    moved: bool,
    coverage: bool,
    frame: u32,
    /// `places`' frames by object from `first` on: the runs look one up for every place.
    until: Vec<u32>,
    /// By object from `first` on: its boxes where its world box does not do (`order::shape`).
    shapes: Vec<Option<order::Shape>>,
    pending_shapes: BTreeMap<u64, PendingShapes>,
    /// The panes in the order of their places, each with its key: kept, so that the next sort
    /// starts from it.
    ranked: Vec<(f32, u32)>,
    /// By slot from `first` on: the newest record staged for it, until a direct write. Only the
    /// order reads it: a staged copy can be late or never come.
    staged: BTreeMap<usize, GpuObject>,
    /// What the last order could not put right.
    unsure: order::Unsure,
    /// The eye and frustum `ranked` was sorted for; None when the panes or a record changed since.
    sorted_for: Option<([f32; 3], Vec<[f32; 4]>)>,
    /// The wide panes the last order placed by their planes.
    painted: Vec<u32>,
    /// By pane (its number in the object table's order): its place.
    order: Vec<u32>,
    /// (`--sealed-rooms`) what the coming runs prove their panes against; no volumes: none sealed.
    rooms: Rooms,
    /// The panes the last runs found sealed.
    sealed: u32,
    /// The order a test gives by hand, farthest first.
    #[cfg(test)]
    by_hand: Option<Vec<u32>>,
}

/// Which shader a pane takes.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Class {
    General,
    Plain,
    /// (`--sealed-rooms`) plain, and its box is proven sealed this frame
    Sealed,
}

/// Places drawn by one shader, in one call.
type Run = (Class, Range<u32>);

/// (`--sealed-rooms`) The frame's interior volumes, as the GPU has them.
#[derive(Default)]
pub(crate) struct Rooms {
    pub volumes: Vec<InteriorVolume>,
    /// The shaders were built with `--enclosed-light`.
    pub enclosed: bool,
}

/// Two runs of one shader are drawn as one across this many empty places at most.
const BRIDGE: u32 = 8;

fn is_pane(o: &GpuObject) -> bool {
    o.kind & BLEND_BIT != 0 && o.index_count > 0
}

impl Panes {
    fn new(objects: &[GpuObject], materials: &[GpuMaterial], first: usize) -> Self {
        let objects = objects[first.min(objects.len())..].to_vec();
        let places = objects.iter().enumerate().filter(|(_, o)| is_pane(o)).map(|(i, _)| ((first + i) as u32, 0)).collect();
        let (shapes, until) = (vec![None; objects.len()], vec![0; objects.len()]);
        Self {
            first,
            objects,
            plain: materials.iter().map(plain).collect(),
            places,
            moved: true,
            coverage: false,
            frame: 1,
            until,
            shapes,
            pending_shapes: BTreeMap::new(),
            ranked: vec![],
            staged: BTreeMap::new(),
            unsure: Default::default(),
            sorted_for: None,
            painted: vec![],
            order: vec![],
            rooms: Rooms::default(),
            sealed: 0,
            #[cfg(test)]
            by_hand: None,
        }
    }

    /// Boxes the pieces of the panes the city starts with.
    fn shape(&mut self, vertices: &[Vertex], indices: &[u32]) {
        for (o, shape) in self.objects.iter().zip(&mut self.shapes) {
            *shape = is_pane(o).then(|| order::shape(o, vertices, indices)).flatten();
        }
    }

    fn queue_model(&mut self, base: ArenaBase, objects: &[GpuObject], vertices: &[Vertex], indices: &[u32]) {
        let offset = u64::from(base.object) * size_of::<GpuObject>() as u64;
        self.pending_shapes.remove(&offset);
        let mut rows = Vec::new();
        for (i, o) in objects.iter().enumerate().filter(|(_, o)| is_pane(o)) {
            let Some(row) = (base.object as usize + i).checked_sub(self.first) else { continue };
            if row < self.shapes.len() && let Some(shape) = order::Shape::uploaded(o, base, vertices, indices) {
                rows.push((row, shape));
            }
        }
        if !rows.is_empty() {
            self.pending_shapes.insert(offset, PendingShapes { bytes: std::mem::size_of_val(objects), rows });
        }
    }

    fn cancel_model(&mut self, object: u32) {
        self.pending_shapes.remove(&(u64::from(object) * size_of::<GpuObject>() as u64));
    }

    /// Puts the panes in the order for `eye` and the frustum `planes`; true when a pane's place
    /// changed. A still camera over an unchanged table costs nothing.
    fn sort(&mut self, eye: [f32; 3], planes: &[[f32; 4]]) -> bool {
        if self.sorted_for.as_ref().is_some_and(|(e, p)| *e == eye && p == planes) && !self.moved {
            return false;
        }
        let (first, objects) = (self.first, &self.objects);
        if self.moved || self.ranked.len() != self.places.len() {
            // the panes that stay keep their order, the new ones follow
            let mut new: Vec<bool> = vec![false; objects.len()];
            self.places.keys().for_each(|&o| new[o as usize - first] = true);
            self.ranked.retain(|&(_, o)| std::mem::take(&mut new[o as usize - first]));
            self.ranked.extend((first..).zip(new).filter(|(_, new)| *new).map(|(o, _)| (0.0, o as u32)));
        }
        let (staged, shapes) = (&self.staged, &self.shapes);
        let record = |object: u32| staged.get(&(object as usize - first)).unwrap_or(&objects[object as usize - first]);
        for (key, object) in &mut self.ranked {
            *key = order::key(record(*object), shapes[*object as usize - first].as_ref(), eye);
        }
        // farthest first; equal keys by the object's number, so the order never flickers.
        // (the standard stable sort takes a nearly sorted list in nearly one pass)
        self.ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        self.unsure = order::paint(&mut self.ranked, record, |object| shapes[object as usize - first].as_ref(), eye, planes, &mut self.painted);
        #[cfg(test)]
        if let Some(by_hand) = &self.by_hand {
            self.ranked.sort_by_key(|(_, o)| by_hand.iter().position(|h| h == o));
        }
        self.sorted_for = Some((eye, planes.to_vec()));
        // each pane's number is its rank in `places`
        let mut pane = vec![0u32; objects.len()];
        (0..).zip(self.places.keys()).for_each(|(n, &o)| pane[o as usize - first] = n);
        let mut order = vec![0u32; self.ranked.len()];
        (0..).zip(&self.ranked).for_each(|(place, &(_, o))| order[pane[o as usize - first] as usize] = place);
        let changed = order != self.order;
        self.order = order;
        changed
    }

    /// The objects a write of `bytes` at `offset` of the table touches, by their place in `objects`.
    fn touched(&self, offset: u64, bytes: usize) -> Range<usize> {
        let size = size_of::<GpuObject>();
        let (start, end) = (offset as usize / size, (offset as usize + bytes).div_ceil(size));
        let last = self.first + self.objects.len();
        start.clamp(self.first, last) - self.first..end.clamp(self.first, last) - self.first
    }

    /// The table was written at `offset`, with all writes before the coming frame's draws.
    fn write(&mut self, offset: u64, data: &[u8]) {
        let base = self.first * size_of::<GpuObject>();
        let touched = self.touched(offset, data.len());
        if data.is_empty() || touched.is_empty() {
            return;
        }
        let table: &mut [u8] = bytemuck::cast_slice_mut(&mut self.objects);
        let from = (offset as usize).max(base);
        let to = (offset as usize + data.len()).min(base + table.len());
        table[from - base..to - base].copy_from_slice(&data[from - offset as usize..to - offset as usize]);
        // An arena slot may be reused with the same addresses and bounds.
        // Never reuse its previous planes on a replacement record.
        self.shapes[touched.clone()].fill(None);
        if let Some(pending) = self.pending_shapes.remove(&offset)
            && pending.bytes == data.len()
        {
            for (row, shape) in pending.rows {
                if shape.matches_upload(&self.objects[row]) {
                    self.shapes[row] = Some(shape);
                }
            }
        }
        self.sorted_for = None; // a box may have moved
        self.staged.retain(|i, _| !touched.contains(i));
        self.keep(touched, self.frame + VOLATILE_FRAMES);
    }

    /// A staged copy of `data` may write there: now, frames later or never, whatever is written
    /// meanwhile. The bytes are kept beside the table, for the order alone.
    fn stage(&mut self, offset: u64, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let touched = self.touched(offset, data.len());
        let size = size_of::<GpuObject>();
        for i in touched.clone() {
            self.shapes[i] = None; // an uncommitted copy has no verified planes
            let start = (self.first + i) * size;
            let (from, to) = ((offset as usize).max(start), (offset as usize + data.len()).min(start + size));
            let held = self.staged.entry(i).or_insert(self.objects[i]);
            bytemuck::bytes_of_mut(held)[from - start..to - start].copy_from_slice(&data[from - offset as usize..to - offset as usize]);
        }
        self.sorted_for = None;
        self.keep(touched, u32::MAX);
    }

    /// The touched panes, new and gone, are drawn by the general shader up to frame `until`.
    fn keep(&mut self, touched: Range<usize>, until: u32) {
        for i in touched {
            let object = (self.first + i) as u32;
            match self.places.get_mut(&object) {
                Some(kept) => {
                    *kept = until.max(*kept);
                    self.until[i] = *kept;
                }
                None if until == u32::MAX || is_pane(&self.objects[i]) => {
                    self.places.insert(object, until);
                    self.until[i] = until;
                    self.moved = true;
                }
                None => {}
            }
        }
    }

    /// The coming frame's draws for a camera with these frustum planes and this eye, and whether
    /// a pane's place changed.
    fn runs(&mut self, planes: &[[f32; 4]], eye: [f32; 3]) -> (Vec<Run>, bool) {
        self.frame += 1;
        let (frame, first, objects) = (self.frame, self.first, &self.objects);
        let before = self.places.len();
        self.places.retain(|&object, until| *until >= frame || is_pane(&objects[object as usize - first]));
        self.moved |= self.places.len() != before;
        let reordered = self.sort(eye, planes);
        let objects = &self.objects;
        let mut runs: Vec<Run> = vec![];
        let mut sealed = 0;
        for (place, &(_, object)) in (0..).zip(&self.ranked) {
            let o = &objects[object as usize - first];
            let sure = self.until[object as usize - first] < frame;
            if sure && !crate::draw_ranges::meets(o, planes) {
                continue;
            }
            let plain = sure && KINDS.iter().any(|&k| o.kind == k as u32 | BLEND_BIT) && self.plain.get(o.material as usize).is_some_and(|p| *p);
            // (a `Model` alone: a landmark's deck can see its own sky, which the proof does not ask about)
            let class = if !plain {
                Class::General
            } else if o.kind == ObjectKind::Model as u32 | BLEND_BIT && crate::sealed_rooms::sealed(&self.rooms.volumes, self.rooms.enclosed, o.min, o.max) {
                sealed += 1;
                Class::Sealed
            } else {
                Class::Plain
            };
            match runs.last_mut() {
                Some((c, run)) if *c == class && place - run.end <= BRIDGE => run.end = place + 1,
                _ => runs.push((class, place..place + 1)),
            }
        }
        self.sealed = sealed;
        (runs, reordered)
    }

    /// For each object from `first` on its pane number, or `u32::MAX`.
    fn table(&self) -> Vec<u32> {
        let mut table = vec![u32::MAX; self.objects.len()];
        for (pane, &object) in (0..).zip(self.places.keys()) {
            table[object as usize - self.first] = pane;
        }
        table
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    first: u32,
    places: u32,
    /// The list's first command in the draw buffer.
    list: u32,
    coverage: u32,
}

/// What the renderer hands over.
pub(crate) struct Init<'a> {
    pub recipe: Arc<CityRecipe>,
    pub features: look::ShaderFeatures,
    /// The traced glass's layout, whether its shader goes without the park's bindings, and its pipeline.
    pub layout: &'a wgpu::PipelineLayout,
    pub strip: bool,
    pub general: &'a RenderPipeline,
    pub materials: &'a [GpuMaterial],
    pub objects: &'a [GpuObject],
    pub blend_first: u32,
    pub draw_buf: &'a wgpu::Buffer,
    pub counter_buf: &'a wgpu::Buffer,
    /// The geometry the city starts with, for the panes' boxes.
    pub vertices: &'a [Vertex],
    pub indices: &'a [u32],
}

enum Shader {
    Building(mpsc::Receiver<anyhow::Result<RenderPipeline>>),
    Built(RenderPipeline),
    Failed,
}

/// One frame's see-through city.
pub(crate) struct Frame {
    plain: RenderPipeline,
    general_only: bool,
    sealed: Option<RenderPipeline>,
    places: u32,
    runs: Vec<Run>,
}

impl Frame {
    /// The commands it draws, empty ones too.
    pub(crate) fn issued(&self) -> u32 {
        self.runs.iter().map(|(_, run)| run.len() as u32).sum()
    }
}

/// What builds a plain panes' shader.
struct Second {
    device: wgpu::Device,
    recipe: Arc<CityRecipe>,
    layout: wgpu::PipelineLayout,
    src: Arc<str>,
}

impl Second {
    /// Builds `src` on a thread of its own.
    fn build(&self, name: &'static str, src: Arc<str>) -> Shader {
        let (sender, built) = mpsc::channel();
        let (device, recipe, pipeline_layout) = (self.device.clone(), self.recipe.clone(), self.layout.clone());
        let run = move || {
            let build = || {
                let label = crate::early_tests::label(name, crate::early_tests::glass_switch());
                let module = pipeline_threads::module(&device, Some(&label), &src);
                Ok(recipe.pipeline(&device, &pipeline_layout, &module, name, true, false))
            };
            let _ = sender.send(pipeline_threads::detach(|| pipeline_threads::checked(&device, build)).0); // (the renderer may be gone)
        };
        std::thread::Builder::new().name("glass-runs".into()).spawn(run).expect("a thread for a shader");
        Shader::Building(built)
    }
}

#[derive(Default)]
struct Coverage {
    clustered: bool,
    // Recreate the ring when ownership changes so a fallback can never
    // inherit a sample from a previous activation.
    ordered: Option<(bool, crate::city_counts::Ring)>,
}

impl Coverage {
    fn status(&self) -> serde_json::Value {
        use serde_json::json;
        if !self.clustered {
            return json!({"owner":"ordinary"});
        }
        let Some((general_only, ring)) = &self.ordered else {
            return json!({"owner":"cull_list"});
        };
        let sample = ring.latest().map(|(age, words)| json!({
            "age":age, "listed":words[1], "placed":words[2], "triangles":words[3],
            "unplaced":words[0], "duplicate_places":words[4],
        }));
        json!({
            "owner":if *general_only { "ordered_general" } else { "ordered_material" },
            "commands":sample,
        })
    }
}

pub(crate) struct GlassRuns {
    panes: Mutex<Panes>,
    general: RenderPipeline,
    plain: Mutex<Shader>,
    /// What the plain shader was made of, and (`--lamp-kinds`) the one with the lamp loop of
    /// interior tubes, asked for by the first frame that could use it.
    second: Second,
    lamps: Mutex<Option<Shader>>,
    /// (`--sealed-rooms`) the plain shader for sealed panes, without and with the tube loop.
    sealed: [Mutex<Option<Shader>>; 2],
    params: wgpu::Buffer,
    list: u32,
    table: wgpu::Buffer,
    /// By pane: its place.
    order: wgpu::Buffer,
    /// How many commands of the list had no place, then a command for each place.
    commands: wgpu::Buffer,
    kernels: [wgpu::ComputePipeline; 2],
    group: wgpu::BindGroup,
    coverage: Mutex<Coverage>,
    frames: AtomicU64,
    /// The last frame's panes in view, those of them with the plain shader, draw calls, panes
    /// proven sealed and places drawn with the sealed shader.
    last: [AtomicU64; 5],
}

impl GlassRuns {
    pub(crate) fn new(d: &wgpu::Device, init: &Init<'_>) -> Option<Self> {
        let mut panes = Panes::new(init.objects, init.materials, init.blend_first as usize);
        if panes.objects.is_empty() {
            return None;
        }
        panes.shape(init.vertices, init.indices);
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
        let entries = [entry(0, wgpu::BufferBindingType::Uniform), entry(1, storage(true)), entry(2, storage(true)), entry(3, storage(true)), entry(4, storage(false)), entry(5, storage(true))];
        let group_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("glass-runs"), entries: &entries });
        let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("glass-runs"), bind_group_layouts: &[Some(&group_layout)], immediate_size: 0 });
        let module = pipeline_threads::module(d, Some("glass_runs.wgsl"), crate::wgsl!("glass_runs.wgsl"));
        let kernels = ["clear", "place"].map(|entry| {
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&format!("glass-runs-{entry}")),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        let buffer = |label, size, usage| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        let objects = panes.objects.len() as u64;
        let params = buffer("glass-runs-params", size_of::<Params>() as u64, Usage::UNIFORM | Usage::COPY_DST);
        let table = buffer("glass-runs-table", 4 * objects, Usage::STORAGE | Usage::COPY_DST);
        let commands = buffer("glass-runs-commands", (objects + 1) * DRAW_ARGS_BYTES, Usage::STORAGE | Usage::INDIRECT | Usage::COPY_SRC);
        let order = buffer("glass-runs-order", 4 * objects, Usage::STORAGE | Usage::COPY_DST);
        let bound = [&params, init.draw_buf, init.counter_buf, &table, &commands, &order];
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("glass-runs"),
            layout: &group_layout,
            entries: &std::array::from_fn::<_, 6, _>(|i| wgpu::BindGroupEntry { binding: i as u32, resource: bound[i].as_entire_binding() }),
        });
        // Built on a thread of its own: the list is drawn as before meanwhile.
        let second = Second { device: d.clone(), recipe: init.recipe.clone(), layout: init.layout.clone(), src: source(&CityRecipe::blend_rt_source_on(d, init.features, init.strip)).into() };
        let plain = second.build("draw-blend-rt-plain", second.src.clone());
        Some(Self {
            panes: Mutex::new(panes),
            general: init.general.clone(),
            plain: Mutex::new(plain),
            second,
            lamps: Mutex::new(None),
            sealed: Default::default(),
            params,
            list: init.objects.len() as u32,
            table,
            order,
            commands,
            kernels,
            group,
            coverage: Default::default(),
            frames: AtomicU64::new(0),
            last: Default::default(),
        })
    }

    /// See [`Panes::write`].
    pub(crate) fn write(&self, offset: u64, data: &[u8]) {
        self.panes.lock().unwrap().write(offset, data);
    }

    /// See [`Panes::stage`].
    pub(crate) fn stage(&self, offset: u64, data: &[u8]) {
        self.panes.lock().unwrap().stage(offset, data);
    }

    fn plain(&self) -> Option<RenderPipeline> {
        Self::ready(&mut self.plain.lock().unwrap())
    }

    /// (`--lamp-kinds`) The plain shader with the lamp loop of interior tubes, asked for by the
    /// first call.
    fn lamp_plain(&self) -> Option<RenderPipeline> {
        let mut lamps = self.lamps.lock().unwrap();
        Self::ready(lamps.get_or_insert_with(|| {
            crate::lamp_kinds::source(&self.second.src).map_or(Shader::Failed, |src| self.second.build("draw-blend-rt-plain-lamps", src.into()))
        }))
    }

    /// (`--sealed-rooms`) The plain shader for sealed panes, with the tube loop or without,
    /// asked for by the first call.
    fn sealed_plain(&self, tubes: bool) -> Option<RenderPipeline> {
        let mut sealed = self.sealed[usize::from(tubes)].lock().unwrap();
        Self::ready(sealed.get_or_insert_with(|| {
            let src = crate::sealed_rooms::source(&self.second.src);
            let (name, src) = if tubes {
                ("draw-blend-rt-plain-sealed-lamps", src.and_then(|s| crate::lamp_kinds::source(&s)))
            } else {
                ("draw-blend-rt-plain-sealed", src)
            };
            src.map_or(Shader::Failed, |src| self.second.build(name, src.into()))
        }))
    }

    fn ready(plain: &mut Shader) -> Option<RenderPipeline> {
        if let Shader::Building(built) = &*plain {
            match built.try_recv() {
                Ok(Ok(pipeline)) => *plain = Shader::Built(pipeline),
                Err(mpsc::TryRecvError::Empty) => {}
                failed => {
                    eprintln!("glass by material: the plain panes' shader did not build, they keep the general one: {failed:?}");
                    *plain = Shader::Failed;
                }
            }
        }
        if let Shader::Built(p) = plain { Some(p.clone()) } else { None }
    }

    /// The frame about to be recorded, for a camera with these planes and this eye: nothing while
    /// the list has to be drawn. `general`: the pipeline the list would be drawn with.
    /// `tubes`: (`--lamp-kinds`) the light list holds interior tubes alone.
    /// `rooms`: (`--sealed-rooms`) this frame's interior volumes; none without the switch.
    pub(crate) fn begin(&self, queue: &wgpu::Queue, general: Option<&RenderPipeline>, planes: &[[f32; 4]], eye: [f32; 3], tubes: bool, rooms: Rooms, clustered: bool) -> Option<Frame> {
        if general != Some(&self.general) {
            return None;
        }
        let (mut plain, general_only) = match self.plain() {
            Some(p) => (p, false),
            None if clustered => (self.general.clone(), true),
            None => return None,
        };
        let mut lamps = false;
        if !general_only && tubes && let Some(own) = self.lamp_plain() {
            (plain, lamps) = (own, true);
        }
        // (the sealed shader of the same lamp loop, or none: every pane stays with the plain one)
        let sealed = (!general_only && !rooms.volumes.is_empty()).then(|| self.sealed_plain(lamps)).flatten();
        let mut panes = self.panes.lock().unwrap();
        panes.rooms = if sealed.is_some() { rooms } else { Rooms::default() };
        let (mut runs, reordered) = panes.runs(planes, eye);
        if general_only {
            for (class, _) in &mut runs {
                *class = Class::General;
            }
        }
        if reordered {
            queue.write_buffer(&self.order, 0, bytemuck::cast_slice(&panes.order));
        }
        let places = panes.places.len() as u32;
        let moved = std::mem::take(&mut panes.moved);
        if moved {
            queue.write_buffer(&self.table, 0, bytemuck::cast_slice(&panes.table()));
        }
        if moved || panes.coverage != clustered {
            panes.coverage = clustered;
            queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&Params { first: panes.first as u32, places, list: self.list, coverage: u32::from(clustered) }));
        }
        let proven = panes.sealed;
        drop(panes);
        let frame = Frame { plain, general_only, sealed, places, runs };
        let of = |class| frame.runs.iter().filter(|(c, _)| *c == class).map(|(_, run)| run.len() as u32).sum();
        let (own, shut): (u32, u32) = (of(Class::Plain), of(Class::Sealed));
        for (last, now) in self.last.iter().zip([frame.issued(), own, frame.runs.len() as u32, proven, shut]) {
            last.store(u64::from(now), Ordering::Relaxed);
        }
        self.frames.fetch_add(1, Ordering::Relaxed);
        Some(frame)
    }

    /// Command zero is reserved for the scatter's counts and never drawn.
    /// Copy only its five words, without waiting on the GPU.
    pub(crate) fn record_coverage(&self, enc: &mut wgpu::CommandEncoder, frame: Option<&Frame>, clustered: bool) {
        let mut c = self.coverage.lock().unwrap();
        c.clustered = clustered;
        let Some(frame) = frame.filter(|_| clustered) else {
            c.ordered = None;
            return;
        };
        if c.ordered.as_ref().is_none_or(|(general, _)| *general != frame.general_only) {
            c.ordered = Some((frame.general_only, crate::city_counts::Ring::new(&self.second.device, 5)));
        }
        let (_, ring) = c.ordered.as_ref().unwrap();
        ring.record(enc, &[(&self.commands, 0, DRAW_ARGS_BYTES)]);
    }

    /// Moves the list's commands to their places, after the last cull that adds to it.
    pub(crate) fn place(&self, pass: &mut wgpu::ComputePass<'_>, frame: &Frame) {
        pass.set_bind_group(0, &self.group, &[]);
        for kernel in &self.kernels {
            pass.set_pipeline(kernel);
            pass.dispatch_workgroups((frame.places + 1).div_ceil(64), 1, 1);
        }
    }

    /// Draws the panes, with the see-through pass's groups and buffers bound. `general`: the
    /// pipeline the list would be drawn with.
    pub(crate) fn draw(&self, pass: &mut wgpu::RenderPass<'_>, general: &RenderPipeline, frame: &Frame) {
        let mut set = None;
        for (class, run) in &frame.runs {
            if set.replace(*class) != Some(*class) {
                pass.set_pipeline(match class {
                    Class::General => general,
                    Class::Plain => &frame.plain,
                    Class::Sealed => frame.sealed.as_ref().unwrap_or(&frame.plain),
                });
            }
            pass.multi_draw_indexed_indirect(&self.commands, u64::from(run.start + 1) * DRAW_ARGS_BYTES, run.len() as u32);
        }
    }

    fn status(&self) -> serde_json::Value {
        let shader = match &*self.plain.lock().unwrap() {
            Shader::Building(_) => "building",
            Shader::Built(_) => "built",
            Shader::Failed => "failed",
        };
        let [drawn, plain, runs, sealed, shut] = self.last.each_ref().map(|n| n.load(Ordering::Relaxed));
        serde_json::json!({
            "frames": self.frames.load(Ordering::Relaxed),
            "clustered": self.coverage.lock().unwrap().status(),
            "shader": shader,
            "lamp_shader": matches!(*self.lamps.lock().unwrap(), Some(Shader::Built(_))),
            "panes": self.panes.lock().unwrap().places.len(),
            "drawn": drawn,
            "with_the_plain_shader": plain,
            "sealed_shader": self.sealed.iter().any(|s| matches!(*s.lock().unwrap(), Some(Shader::Built(_)))),
            "sealed_objects": sealed,
            "with_the_sealed_shader": shut,
            "calls": runs,
            "split": self.panes.lock().unwrap().unsure.split,
            "crossed": self.panes.lock().unwrap().unsure.crossed,
            "left": self.panes.lock().unwrap().unsure.left,
            "pairs": self.panes.lock().unwrap().unsure.pairs,
        })
    }
}

impl crate::Renderer {
    /// Use the same fitted glass as startup geometry. Call before the
    /// model's complete object write while its CPU geometry is available.
    pub fn queue_model_panes(&self, base: ArenaBase, objects: &[GpuObject], vertices: &[Vertex], indices: &[u32]) {
        if let Some(g) = &self.glass_runs {
            g.panes.lock().unwrap().queue_model(base, objects, vertices, indices);
        }
    }

    pub fn cancel_model_panes(&self, object: u32) {
        if let Some(g) = &self.glass_runs {
            g.panes.lock().unwrap().cancel_model(object);
        }
    }

    /// (`--glass-by-material`) what the see-through pass's own shaders did last; `null` without them
    pub fn glass_runs_status(&self) -> serde_json::Value {
        self.glass_runs.as_ref().map_or(serde_json::Value::Null, GlassRuns::status)
    }
}
