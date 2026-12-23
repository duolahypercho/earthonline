//! `--posed-page-cull` (off by default): each virtual sun page draws only the
//! trees and plants that can reach it, not every prop caster of cascade 0
//! (props_page_cull.wgsl). The picture is the same: one left out has no vertex
//! on the page, by its pose (crown shape, ground shear, lean, thinning) and
//! `pr_caster_reach` (props_caster_bound.wgsl). Every other prop is drawn into
//! every page as before: only the street, palm, species, arbor, vegetation and
//! street furniture models are bounded, and the fig's rigged meshes are not.
//!
//! Without the switch nothing is made. Lab toggle `posed_page_cull`, in a launch
//! with the switch.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use bytemuck::{Pod, Zeroable};

use crate::props_lib::PropLibrary;

/// Virtual page slots (virtual_shadow `SLOTS`).
const PAGES: u64 = 8;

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
#[cfg(test)]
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

/// The models whose vertex stage adds nothing but `pr_caster_reach` to their pose.
fn bounded_model(id: u32) -> bool {
    use crate::props_lib2 as lib2;
    let arbor = lib2::arbor_models::ARBOR_BASE..lib2::arbor_models::ARBOR_BASE + lib2::arbor_models::ARBOR_MODELS;
    let veg = lib2::vegetation_models::VEG_BASE..lib2::vegetation_models::VEG_BASE + lib2::vegetation_models::COUNT;
    // The street furniture catalogue (hydrants to signal cabinets) is rigid: its
    // scale and yaw, and `pr_wind` for any vertex with sway. No kind in it leans,
    // shears or floats (the sign post and the tactile pad lie outside it).
    let furniture = (eo_props::Model::Hydrant as u32..=eo_props::Model::SignalCabinet as u32).contains(&id);
    furniture || id == eo_props::Model::Tree as u32 || id == eo_props::Model::Palm as u32 || (lib2::TREE_BASE..lib2::OH_BASE).contains(&id) || arbor.contains(&id) || veg.contains(&id)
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

/// Each model's box and sway over every vertex any of its levels draws, and
/// the repeats of the repeated streams. None where streams repeat by different
/// counts, which the kernel could not tell apart.
pub(crate) fn model_bounds(lib: &PropLibrary) -> Option<(Vec<ModelBound>, u32)> {
    let mut repeats = lib.meshes.iter().filter(|m| m.pad & REPEATED_MESH != 0).map(|m| m.pad & 0xffff);
    let repeat = repeats.next().unwrap_or(1).max(1);
    if repeats.any(|r| r != repeat) {
        return None;
    }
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
                let (mut lo, mut hi, mut wmax, mut known) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3], 0.0f32, true);
                for mesh in model.meshes.iter().filter_map(|&m| lib.meshes.get(m as usize)) {
                    for (first, count) in [(mesh.first, mesh.count), (mesh.cut_first, mesh.cut_count)] {
                        for &i in &lib.indices[first as usize..(first + count) as usize] {
                            let v = &lib.vertices[(i as i64 + i64::from(mesh.base_vertex)) as usize];
                            for k in 0..3 {
                                lo[k] = lo[k].min(v.pos[k]);
                                hi[k] = hi[k].max(v.pos[k]);
                            }
                            // the sway attribute; -1 - w is a survey card's bend, under -2 a bud word
                            let w = f32::from_bits(v.pad);
                            known &= w >= -2.0 && !FIG_TAGS.contains(&(v.pad & 0xff00_0000));
                            wmax = wmax.max(if w > -1.0 { w } else { -1.0 - w });
                        }
                    }
                }
                if !known || !lo.iter().chain(&hi).chain([&wmax]).all(|v| v.is_finite()) {
                    return ModelBound::default();
                }
                // a palm's fronds sway by their place under weather wind (`pr_wind`)
                let wmax = if palm { wmax.max(1.3) } else { wmax };
                // thinning scales the whole instance by 0..=grows about its root
                let (flags, grows) = pose(id as u32, shaped_crowns);
                if let Some(grows) = grows {
                    (lo, hi) = (lo.map(|v| (v * grows).min(0.0)), hi.map(|v| (v * grows).max(0.0)));
                }
                ModelBound { lo, wmax, hi, flags: CULLABLE | flags | if palm { PALM } else { 0 } }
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
        let visible = buffer("prop page visible", PAGES * u64::from(cap) * 4, U::STORAGE);
        let wind = Params { meshes, cap, models: bounds.len() as u32, repeats, ..Default::default() };
        let counts = buffer("prop page cull counts", COUNT_BYTES, U::STORAGE | U::COPY_SRC | U::COPY_DST);
        let status = Status { feedback: crate::bounds::Feedback::new(device, COUNT_BYTES), frame: 0, last: (0, [0; 16]) };
        Self { pipeline, params, models, cmds, visible, wind: std::sync::Mutex::new(wind), counts, status: std::sync::Mutex::new(status) }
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
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("prop page cull"), timestamp_writes: None });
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
        })
    }
}

#[cfg(test)]
#[path = "props_page_cull_tests.rs"]
mod tests;
