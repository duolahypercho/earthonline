//! `--posed-page-cull` (off by default): each virtual sun page draws only the
//! trees and plants that can reach it, not every prop caster of cascade 0
//! (props_page_cull.wgsl). The picture is the same: one left out has no vertex
//! on the page, by its pose (crown shape, ground shear, lean, thinning) and
//! `pr_caster_reach` (props_caster_bound.wgsl). Every other prop is drawn into
//! every page as before: only the street, palm, species, arbor, vegetation,
//! surveyed and street furniture models are bounded, and the fig's rigged meshes are not.
//!
//! Without the switch nothing is made. Lab toggle `posed_page_cull`, in a launch
//! with the switch.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use bytemuck::{Pod, Zeroable};

use crate::props_lib::{GpuPropMesh, GpuPropModel, PropLibrary, PropVertex};

/// Virtual page slots (virtual_shadow `SLOTS`).
const PAGES: u64 = crate::virtual_shadow::VIEW_COUNT;

static ASKED: OnceLock<AtomicBool> = OnceLock::new();

fn cell() -> &'static AtomicBool {
    ASKED.get_or_init(|| {
        let args: Vec<String> = std::env::args().collect();
        AtomicBool::new(crate::facade::last_switch(&args, "--posed-page-cull", "--no-posed-page-cull"))
    })
}

pub fn accepts(arg: &str) -> bool {
    arg == "--posed-page-cull" || arg == "--no-posed-page-cull"
}

pub fn asked() -> bool {
    cell().load(Ordering::Relaxed)
}

/// The page shaders bind all cascades and all virtual views together.
/// Use the layout the renderer actually built, including on a worker
/// thread where the current shader options may belong to a different view.
pub(crate) fn for_shadow_views(views: &wgpu::Buffer) -> bool {
    asked() && views.size() >= crate::look::shadow_view_bytes(true)
}

/// Overrides the command line, for tests (before the props are attached).
pub fn set_asked(on: bool) {
    cell().store(on, Ordering::Relaxed);
}

pub fn on() -> bool {
    crate::lab::toggle_bool("posed_page_cull", asked())
}

/// What the bound needs of a model (the shader's `PcModel`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct ModelBound {
    lo: [f32; 3],
    wmax: f32,
    hi: [f32; 3],
    flags: u32,
}

const CULLABLE: u32 = 1;
const PALM: u32 = 2;
const SHAPE: u32 = 4;
const SHEAR: u32 = 8;
const LEAN: u32 = 16;
/// `pc_blade` (props_page_cull.wgsl): where the two blade lengths lie in `flags`.
const BLADE_H: u32 = 8;
const BLADE_V: u32 = 19;
const BLADE_MAX: u32 = 2047;
/// rigid_vegetation/draw.rs `MESH`, and the tags of the fig's wood and blade vertices.
const REPEATED_MESH: u32 = 0x2000_0000;
const FIG_TAGS: [u32; 2] = [0x5c00_0000, 0x5d00_0000];

/// The shader's `PcParams`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct Params {
    pub wind: [f32; 4],
    pub ws: f32,
    pub rain: f32,
    pub mode: u32,
    pub pages: u32,
    pub meshes: u32,
    pub cap: u32,
    pub models: u32,
    pub repeats: u32,
}

/// props_caster_bound.wgsl `pr_caster_reach`: (horizontal, vertical) metres.
pub(crate) fn reach(wmax: f32, sy: f32, gain: f32, mode: u32, wind: [f32; 4], ws: f32, rain: f32) -> [f32; 2] {
    let w = wmax.max(0.0);
    if mode & 2 == 0 || w <= 0.0 {
        return [0.0; 2];
    }
    let along = wind[0].hypot(wind[1]);
    let (strength, tall) = (wind[2].abs(), sy.abs());
    if mode & 32 == 0 {
        let a = (0.9 + 0.1 * w) * w * strength * tall;
        return [along * a, 0.05 * a];
    }
    let storm = ws.clamp(0.0, 1.0);
    let gust = 0.88 * 0.55 * storm + 0.96 * 1.1;
    let flutter_along = (0.12 + 0.24 * storm) * w;
    let cross_sway = 0.52 * (0.35 + 0.65 * storm);
    let flutter_cross = (0.09 + 0.19 * storm) * w;
    let scale = w * strength * tall * gain;
    let bend = along * scale * (gust + flutter_along + cross_sway + flutter_cross);
    let droop = bend * bend / 5.0 + (0.04 + 0.1 * storm) * w * w * strength * tall;
    let amp = (0.018 + 0.068 * storm + 0.018 * rain.abs()) * w.clamp(0.2, 1.0) * sy.max(0.7);
    [bend + 2.0 * along * amp, droop + 0.8 * amp + 0.05]
}

/// The grove pages are drawn one plant a draw, direct from the CPU, in their own
/// vertex slots (rigid_vegetation/grove): a slot's box about its plant and its
/// largest sway, over every vertex it holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DrawBox([u32; 7]);

impl DrawBox {
    /// None where a vertex is posed by something else than `pr_caster_reach`: a
    /// bud word, a fig or brick-point tag, or a number that is not finite.
    pub fn of(vertices: &[crate::props_lib::PropVertex]) -> Option<Self> {
        let (mut lo, mut hi, mut wmax) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3], 0.0f32);
        for v in vertices {
            let w = f32::from_bits(v.pad);
            if !(w > -2.0) || FIG_TAGS.contains(&(v.pad & 0xff00_0000)) || v.pad & 0xff00_0000 == 0x5e00_0000 {
                return None;
            }
            wmax = wmax.max(if w > -1.0 { w } else { -1.0 - w });
            for k in 0..3 {
                lo[k] = lo[k].min(v.pos[k]);
                hi[k] = hi[k].max(v.pos[k]);
            }
        }
        let all = [lo[0], lo[1], lo[2], hi[0], hi[1], hi[2], wmax];
        all.iter().all(|v| v.is_finite()).then(|| Self(all.map(f32::to_bits)))
    }
}

/// One page's test of such a draw (CPU): a grove plant is model `Tree` at scale 1,
/// yaw 0, with no crown shape, shear or lean, so its pose is its place.
pub(crate) struct PageTest {
    row_x: [f32; 4],
    row_y: [f32; 4],
    wind: Params,
}

impl PageTest {
    /// `view`: the page matrix, columns in order.
    fn new(view: &[f32; 16], wind: Params) -> Self {
        Self { row_x: std::array::from_fn(|k| view[4 * k]), row_y: std::array::from_fn(|k| view[4 * k + 1]), wind }
    }

    /// Whether the box of the plant at `at`, grown by the wind's reach, meets the
    /// page. True for a box that is not known.
    pub fn meets(&self, b: Option<DrawBox>, at: [f32; 3]) -> bool {
        let Some(b) = b else { return true };
        let b = b.0.map(f32::from_bits);
        let w = &self.wind;
        let [along, up] = reach(b[6], 1.0, 1.0, w.mode, w.wind, w.ws, w.rain);
        let grow = [along + 0.05, up + 0.05, along + 0.05];
        let center: [f32; 3] = std::array::from_fn(|k| at[k] + (b[k] + b[k + 3]) * 0.5);
        let extent: [f32; 3] = std::array::from_fn(|k| (b[k + 3] - b[k]) * 0.5 + grow[k]);
        [self.row_x, self.row_y].iter().all(|row| {
            let p = (0..3).map(|k| row[k] * center[k]).sum::<f32>() + row[3];
            let r = (0..3).map(|k| row[k].abs() * extent[k]).sum::<f32>();
            // (false for a non-finite value too: it is kept)
            !(p.abs() > 1.001 + r)
        })
    }
}

/// The models whose vertex stage adds nothing but `pr_caster_reach` to their pose.
fn bounded_model(id: u32) -> bool {
    use crate::props_lib2 as lib2;
    let arbor = lib2::arbor_models::ARBOR_BASE..lib2::arbor_models::ARBOR_BASE + lib2::arbor_models::ARBOR_MODELS;
    let veg = lib2::vegetation_models::VEG_BASE..lib2::vegetation_models::VEG_BASE + lib2::vegetation_models::COUNT;
    // The street furniture catalogue (hydrants to signal cabinets) is rigid: its
    // scale and yaw, and `pr_wind` for any vertex with sway. No kind in it leans,
    // shears or floats (the sign post and the tactile pad lie outside it).
    let furniture = (eo_props::Model::Hydrant as u32..=eo_props::Model::SignalCabinet as u32).contains(&id);
    // The surveyed species are the library's last models: scale, yaw and wind (a
    // Brisbane box with botanical blades holds bud words, which `vertex_box` bounds).
    let surveyed = id >= lib2::SURVEY_BASE;
    surveyed || furniture || id == eo_props::Model::Tree as u32 || id == eo_props::Model::Palm as u32 || (lib2::TREE_BASE..lib2::OH_BASE).contains(&id) || arbor.contains(&id) || veg.contains(&id)
}

/// What the instance may do to a model's points, and the largest factor its
/// distance thinning grows it by (None: never thinned).
fn pose(id: u32, shaped_crowns: bool) -> (u32, Option<f32>) {
    use crate::props_lib2::vegetation_models as veg;
    if !(veg::VEG_BASE..veg::VEG_BASE + veg::COUNT).contains(&id) {
        return (0, None);
    }
    let tree = id < veg::VEG_BASE + veg::V_TREES;
    let fork = (veg::V_FORK..veg::V_FORK + veg::V_FORKS).contains(&id);
    let mut flags = 0;
    if shaped_crowns && (tree || fork) {
        flags |= SHAPE;
    }
    if tree {
        flags |= LEAN;
    } else if id < veg::V_FORK {
        flags |= SHEAR;
    }
    let (from, _, grows) = veg::THIN[(id - veg::VEG_BASE) as usize];
    (flags, (from > 0.0).then_some(grows.max(1.0)))
}

/// A model's box and sway as the cull reads them.
pub(crate) struct VertexBox {
    pub lo: [f32; 3],
    pub hi: [f32; 3],
    pub wmax: f32,
    /// How far a blade stands off its bud (horizontal, vertical), in metres that
    /// the instance does not scale; zero without bud words.
    pub blade: [f32; 2],
}

/// A bud word's blade offset from its bud (props_instance.wgsl `pr_world_leaf`).
fn bud_delta(word: u32) -> [f32; 3] {
    let unit = [0.002, 0.003, 0.005, 0.001][((word >> 27) & 3) as usize];
    [0, 9, 18].map(|shift| (((word >> shift) & 511) as f32 - 256.0) * unit)
}

/// The box and the largest sway over every vertex any of a model's levels draws.
/// With `budded` (the model is `PR_BOX_MODEL`) a blade's word under -2 places its
/// bud, which the box holds, and the bud's bend. None where a vertex is posed by
/// something else than `pr_caster_reach` (a bud word of another model, a fig tag)
/// or a number is not finite.
pub(crate) fn vertex_box(model: &GpuPropModel, meshes: &[GpuPropMesh], indices: &[u32], vertices: &[PropVertex], budded: bool) -> Option<VertexBox> {
    let (mut lo, mut hi, mut wmax, mut known) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3], 0.0f32, true);
    let mut blade = [0.0f32; 2];
    for mesh in model.meshes.iter().filter_map(|&m| meshes.get(m as usize)) {
        for (first, count) in [(mesh.first, mesh.count), (mesh.cut_first, mesh.cut_count)] {
            for &i in &indices[first as usize..(first + count) as usize] {
                let v = &vertices[(i as i64 + i64::from(mesh.base_vertex)) as usize];
                // the sway attribute; -1 - w is a survey card's bend, under -2 a bud word
                let w = f32::from_bits(v.pad);
                let mut at = v.pos;
                if budded && w <= -2.0 {
                    let d = bud_delta(v.pad);
                    at = std::array::from_fn(|k| v.pos[k] - d[k]);
                    blade = [blade[0].max(d[0].hypot(d[2])), blade[1].max(d[1].abs())];
                    wmax = wmax.max(0.6 * (at[1] * 0.1).clamp(0.0, 1.0).powi(2));
                } else {
                    known &= w >= -2.0 && !FIG_TAGS.contains(&(v.pad & 0xff00_0000));
                    wmax = wmax.max(if w > -1.0 { w } else { -1.0 - w });
                }
                for k in 0..3 {
                    lo[k] = lo[k].min(at[k]);
                    hi[k] = hi[k].max(at[k]);
                }
            }
        }
    }
    (known && lo.iter().chain(&hi).chain([&wmax]).all(|v| v.is_finite())).then_some(VertexBox { lo, hi, wmax, blade })
}

/// The blade batch fits the ordinary views (rigid_vegetation/draw.rs).
/// Its signed instance indices must also fit the last virtual page. An
/// ambiguous stride or an unsafe page address keeps the original C0 draws.
fn page_repeats(meshes: &[GpuPropMesh]) -> Option<u32> {
    let mut repeats = meshes.iter().filter(|m| m.pad & REPEATED_MESH != 0).map(|m| m.pad & 0xffff);
    let repeat = repeats.next().unwrap_or(1);
    let limit = i32::MAX as u64 / (PAGES * u64::from(crate::props::INSTANCE_CAPACITY));
    (repeat != 0 && u64::from(repeat) <= limit && repeats.all(|r| r == repeat)).then_some(repeat)
}

/// Each model's box and sway over every vertex any of its levels draws, and
/// the repeats of the repeated streams.
pub(crate) fn model_bounds(lib: &PropLibrary) -> Option<(Vec<ModelBound>, u32)> {
    let repeat = page_repeats(&lib.meshes)?;
    let shaped_crowns = crate::park_tree_mesh::wind_forms();
    Some((
        lib.models
            .iter()
            .enumerate()
            .map(|(id, model)| {
                if !bounded_model(id as u32) {
                    return ModelBound::default();
                }
                let palm = id as u32 == eo_props::Model::Palm as u32;
                let budded = id as u32 == crate::props::box_model();
                let Some(VertexBox { mut lo, mut hi, wmax, blade }) = vertex_box(model, &lib.meshes, &lib.indices, &lib.vertices, budded) else {
                    return ModelBound::default();
                };
                // two lengths in whole millimetres, rounded up, above the flags
                let blade = blade.map(|m| (m * 1000.0).ceil() as u32);
                if blade.iter().any(|&mm| mm > BLADE_MAX) {
                    return ModelBound::default();
                }
                // a palm's fronds sway by their place under weather wind (`pr_wind`)
                let wmax = if palm { wmax.max(1.3) } else { wmax };
                // thinning scales the whole instance by 0..=grows about its root
                let (flags, grows) = pose(id as u32, shaped_crowns);
                if let Some(grows) = grows {
                    (lo, hi) = (lo.map(|v| (v * grows).min(0.0)), hi.map(|v| (v * grows).max(0.0)));
                }
                ModelBound { lo, wmax, hi, flags: CULLABLE | flags | if palm { PALM } else { 0 } | blade[0] << BLADE_H | blade[1] << BLADE_V }
            })
            .collect(),
        repeat,
    ))
}

pub(crate) fn source() -> String {
    format!("{}\n{}", crate::wgsl!("props_caster_bound.wgsl"), crate::wgsl!("props_page_cull.wgsl"))
}

/// The kernel, its lists and the bind group the pages' draws read them by.
pub(crate) struct PageCull {
    pipeline: wgpu::ComputePipeline,
    params: wgpu::Buffer,
    models: wgpu::Buffer,
    pub cmds: wgpu::Buffer,
    pub visible: wgpu::Buffer,
    /// the frame's wind, as the props' shadow uniform has it.
    pub wind: std::sync::Mutex<Params>,
    counts: wgpu::Buffer,
    status: std::sync::Mutex<Status>,
    /// this encode's page matrices, for the draws tested on the CPU.
    views: std::sync::Mutex<[[f32; 16]; 8]>,
    /// per page the grove draws issued and left out, this frame.
    grove: std::sync::Mutex<[[u32; 2]; 8]>,
}

/// The counters' read-back: per page (instances kept, left out) of a past frame.
struct Status {
    feedback: crate::bounds::Feedback<u64>,
    frame: u64,
    last: (u64, [u32; 16]),
}

const COUNT_BYTES: u64 = 64;

impl PageCull {
    pub fn new(device: &wgpu::Device, (bounds, repeats): (&[ModelBound], u32), meshes: u32, cap: u32) -> Self {
        use wgpu::util::DeviceExt;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("props_page_cull.wgsl"), source: wgpu::ShaderSource::Wgsl(source().into()) });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("prop page cull"), layout: None, module: &module, entry_point: Some("pc_cull"), compilation_options: Default::default(), cache: None });
        let buffer = |label, size, usage| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        use wgpu::BufferUsages as U;
        let params = buffer("prop page cull params", std::mem::size_of::<Params>() as u64, U::UNIFORM | U::COPY_DST);
        let models = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("prop page cull models"), contents: bytemuck::cast_slice(bounds), usage: U::STORAGE });
        let cmds = buffer("prop page commands", PAGES * 2 * u64::from(meshes) * crate::DRAW_ARGS_BYTES, U::STORAGE | U::INDIRECT | U::COPY_DST | U::COPY_SRC);
        let visible_usage = if cfg!(test) { U::STORAGE | U::COPY_SRC } else { U::STORAGE };
        let visible = buffer("prop page visible", PAGES * u64::from(cap) * 4, visible_usage);
        let wind = Params { meshes, cap, models: bounds.len() as u32, repeats, ..Default::default() };
        let counts = buffer("prop page cull counts", COUNT_BYTES + 4, U::STORAGE | U::COPY_SRC | U::COPY_DST);
        let status = Status { feedback: crate::bounds::Feedback::new(device, COUNT_BYTES), frame: 0, last: (0, [0; 16]) };
        Self { pipeline, params, models, cmds, visible, wind: std::sync::Mutex::new(wind), counts, status: std::sync::Mutex::new(status), views: Default::default(), grove: Default::default() }
    }

    /// Make the lists of the pages in `pages` (bits by slot) from cascade 0's.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(&self, device: &wgpu::Device, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, instances: &wgpu::Buffer, visible: &wgpu::Buffer, cmds: &wgpu::Buffer, views: &wgpu::Buffer, pages: u32) {
        let mut p = *self.wind.lock().unwrap();
        p.pages = pages;
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
        let resources = [&self.params, instances, visible, cmds, &self.models, views, &self.cmds, &self.visible, &self.counts];
        let entries: Vec<_> = resources.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("prop page cull"), layout: &self.pipeline.get_bind_group_layout(0), entries: &entries });
        enc.clear_buffer(&self.cmds, 0, None);
        enc.clear_buffer(&self.counts, 0, None);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("prop page cull"), timestamp_writes: crate::pass_stamps::stamp("prop page cull").compute() });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((p.meshes * 16).div_ceil(64), 1, 1);
        }
        let mut s = self.status.lock().unwrap();
        let Status { feedback, frame, last } = &mut *s;
        feedback.collect(|f| *f, |f, words| {
            if let Ok(words) = words[..16].try_into() {
                *last = (f, words);
            }
        });
        *frame += 1;
        feedback.stamp(queue, *frame);
        feedback.record(enc, *frame, &[(&self.counts, COUNT_BYTES, 0)], *frame);
    }

    /// Keep these masks with the sun submission. The standalone prop
    /// status has an independent feedback ring and may lag by a different frame.
    pub(crate) fn copy_caster_classes(&self, enc: &mut wgpu::CommandEncoder, bins: &wgpu::Buffer, offset: u64) {
        enc.copy_buffer_to_buffer(&self.counts, COUNT_BYTES, bins, offset, 4);
    }

    /// The page matrices of this frame (virtual_shadow's rows), before its draws.
    pub fn set_views(&self, views: &[[f32; 64]; 8]) {
        *self.views.lock().unwrap() = std::array::from_fn(|i| std::array::from_fn(|k| views[i][k]));
        *self.grove.lock().unwrap() = Default::default();
    }

    pub fn page_test(&self, slot: usize) -> PageTest {
        PageTest::new(&self.views.lock().unwrap()[slot], *self.wind.lock().unwrap())
    }

    pub fn count_grove(&self, slot: usize, (kept, left_out): (u32, u32)) {
        self.grove.lock().unwrap()[slot] = [kept, left_out];
    }

    pub fn grove_pages(&self) -> Vec<serde_json::Value> {
        self.grove.lock().unwrap().iter().map(|p| serde_json::json!({"kept": p[0], "left_out": p[1]})).collect()
    }

    /// The last read-back's counts: per page slot, instances kept and left out.
    pub fn pages(&self) -> Vec<serde_json::Value> {
        let words = self.status.lock().unwrap().last.1;
        words.chunks(2).map(|p| serde_json::json!({"kept": p[0], "left_out": p[1]})).collect()
    }
}

impl crate::Renderer {
    /// The lab's status row.
    pub fn posed_page_cull_status(&self) -> serde_json::Value {
        let cull = self.props.get().and_then(|p| p.page_cull());
        serde_json::json!({
            "asked": asked(),
            "active": on() && cull.is_some(),
            "pages": cull.map(PageCull::pages),
            "grass_pages": self.groundcover.grass_page_counts(),
            "grove_pages": cull.map(PageCull::grove_pages),
            "people_pages": self.agents.get().and_then(|a| a.page_cull_counts()),
            "skinned_camera": self.agents.get().filter(|_| self.planet.is_none()).and_then(|a| a.skin_camera_status()),
        })
    }
}

#[cfg(test)]
#[path = "props_page_cull_tests.rs"]
mod tests;
