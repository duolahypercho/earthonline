//! (`--car-wear`, CM8's shader half of Docs/CAR-MATERIALS-PLAN.md) The fleet bodies'
//! baked masks in the car shader (car_wear.wgsl).
//!
//! Off by default. Off, the agents' draw source is unchanged but for comment lines
//! (agents_draw.wgsl's CAR_WEAR markers), and group 2's two new slots hold 1 x 1
//! stand-ins.
//!
//! On (on a device with `FEATURES`), a masked body's masks are made ready the first time
//! one of its cars comes within its second level of detail's range. They are not loaded
//! for every body in the library. Loading runs on a thread of its own:
//! - read and verify the 4096 x 4096 PNG and its corner coordinates (eo-agents
//!   automotive/masks.rs);
//! - box-filter the mips and block-compress them to BC7 (the 4096 chain is 22.4 MB
//!   against 89.5 MB of RGBA8);
//! - cache the BC7 chain in `native/cache/vehicle-masks/` by the PNG's digest;
//! - put it on the GPU from `TOP_MIP` (2048: 5.6 MB a body);
//! - lay the body's triangles out in the corner table (car_wear.wgsl).
//!
//! Until a body's masks are on the GPU, it draws as before.

use anyhow::{Context, Result, ensure};
use eo_agents::automotive::masks::{MASK_SIZE, MaskFile, Masks};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, mpsc};

/// What the switch needs from the device: the triangle's index in its draw and the
/// fragment's barycentrics, which find a fragment's three mask coordinates (the masks'
/// coordinates are per triangle corner, split at their islands' seams).
pub const FEATURES: wgpu::Features = wgpu::Features::PRIMITIVE_INDEX.union(wgpu::Features::SHADER_BARYCENTRICS);

/// The corner table's width in texels (car_wear.wgsl `ag_wear_texel`).
const TABLE_WIDTH: u32 = 4096;
/// The smallest mip kept: one BC7 block.
const MIN_MIP: u32 = 4;
/// The finest level put on the GPU, as a step down the 4096 chain (the cache keeps it
/// whole): 1 is 2048 x 2048, 5.6 MB a body with its mips, against 22.4 MB at 4096. The
/// city's GPU memory is over its line (Docs/EARTH-ENGINE-PLAN.md part 7), and a 2048
/// texel spans about 3 mm of a body's side, a 1080p pixel's footprint at 5 m (estimate,
/// measured in CM8: occlusion and cavity are smooth at that scale; edge wear for CM3 to
/// judge). `set_top_mip` for a test.
static TOP_MIP: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);

/// (tests and captures) The finest level later `AgentsGpu`s put on the GPU (`TOP_MIP`).
pub fn set_top_mip(step: u32) {
    TOP_MIP.store(step.min(MASK_SIZE.trailing_zeros() - MIN_MIP.trailing_zeros()), Ordering::Relaxed);
}
/// The cache's format: bump when the chain's making changes.
pub(crate) const CACHE_VERSION: &str = "bc7-box-v1";

static CAR_WEAR: AtomicBool = AtomicBool::new(false);
static SUPPORTED: AtomicBool = AtomicBool::new(false);

/// `--car-wear` / `--no-car-wear` (eo-app main.rs, play.rs, net.rs).
pub fn set_car_wear(on: bool) {
    CAR_WEAR.store(on, Ordering::Relaxed);
}

/// The switch as asked for (the device may still lack `FEATURES`: see `active`): the
/// resident lab's toggle `car_wear` for the side being drawn (`earth_ab --toggle
/// car_wear=1`), else the process's.
pub fn car_wear() -> bool {
    #[cfg(test)]
    if let Some(on) = SCOPED_ON.with(|s| s.get()) {
        return on;
    }
    crate::lab::toggle_bool("car_wear", CAR_WEAR.load(Ordering::Relaxed))
}

/// Set where the device is made (lib.rs `GpuContext::new`): whether it has `FEATURES`.
pub(crate) fn set_supported(on: bool) {
    SUPPORTED.store(on, Ordering::Relaxed);
}

/// The switch, on a device that has what it needs.
pub fn active() -> bool {
    #[cfg(test)]
    if let Some(on) = SCOPED_ON.with(|s| s.get()) {
        return on;
    }
    car_wear() && SUPPORTED.load(Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// (tests) The switch on this thread alone, on a device taken to support it.
    pub(crate) static SCOPED_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the masks load: with the switch, or in the resident lab (every body's at once,
/// so a side that turns the toggle on draws them from its first frame). Without either,
/// group 2 keeps its stand-ins.
pub(crate) fn loads() -> bool {
    SUPPORTED.load(Ordering::Relaxed) && (CAR_WEAR.load(Ordering::Relaxed) || crate::lab::enabled())
}

/// The agents' draw source (agents_draw.wgsl after its own substitutions) with the switch:
/// the markers filled and car_wear.wgsl appended. Unchanged without it. (Every place the
/// agents' draw text is made comes through here: `--car-decals`' code too, car_decals.rs.)
pub(crate) fn source(src: String) -> String {
    let src = crate::plate_blur::source(crate::car_decals::source(src));
    if !active() {
        return src;
    }
    source_on(src)
}

/// [`source`] with the switch on, whatever the switch says (tests).
pub(crate) fn source_on(src: String) -> String {
    // (`--car-wheel-master`) the drawn level already crosses to the fragments as `wheel_lod`:
    // the same word read from there, no second interpolant
    let shared = src.contains("    out.wheel_lod = ag_visible[inst] >> 28u;\n");
    let src = if shared {
        src
    } else {
        src.replacen("// CAR_WEAR_OUT", "@location(9) @interpolate(flat) wear_lod: u32,", 1)
            .replacen("// CAR_WEAR_VERTEX", "out.wear_lod = ag_visible[inst] >> 28u;", 1)
    };
    let src = src
        .replace("in: AgOut /* CAR_WEAR_IN */", "in: AgOut, @builtin(primitive_index) wear_prim: u32, @builtin(barycentric) wear_bary: vec3<f32>")
        .replace("// CAR_WEAR_FS", "ag_wear_begin(in, wear_prim, wear_bary);")
        .replacen("// CAR_WEAR_SURFACE", "ag_wear_surface(&g, in, ag_is_car);", 1);
    // (CM3, car_age.rs) its layer in place of the old grime, the old chalk and car-finish's
    // failed lacquer
    let age = crate::car_age::layer();
    let src = if age {
        src.replacen("/* CAR_WEAR_GRIME */", "false && ", 1)
            .replacen("age /* CAR_WEAR_AGE */", "0.0", 1)
            // car-finish's failed lacquer: CM3's failed clear coat in its place
            .replacen("/* CAR_WEAR_FAIL */ ", "0.0 * ", 1)
    } else {
        src
    };
    // (`--car-paint-master`) the paint's metalness is spent on its flakes by then: the class
    // reads their share of the reflectance
    let code = crate::car_age::code();
    let code = if src.contains("fn ag_cp_paint(") {
        code.replacen("s.metal /* CAR_PAINT_FLAKES */", "select(s.metal, 1.0 - lk_cp_flake.y, lk_cp_on)", 1)
    } else {
        code
    };
    let wear = crate::shader_src::live_wgsl!("car_wear.wgsl");
    let view = VIEW.load(Ordering::Relaxed);
    let wear = if view == 0 { wear.to_owned() } else { wear.replacen("const AG_WEAR_VIEW: u32 = 0u;", &format!("const AG_WEAR_VIEW: u32 = {view}u;"), 1) };
    let wear = if shared { wear.replace("in.wear_lod", "in.wheel_lod") } else { wear };
    let wear = if age { wear } else { wear.replacen("const AG_WEAR_AGE: bool = true;", "const AG_WEAR_AGE: bool = false;", 1) };
    format!("{src}\n{wear}\n{code}")
}

static VIEW: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// (tests and captures) What the masks' code draws in pipelines made after this:
/// 0 the shading, 1 the masks themselves as the albedo, 2 their coordinate
/// (car_wear.wgsl `AG_WEAR_VIEW`).
pub fn set_view(view: u32) {
    VIEW.store(view, Ordering::Relaxed);
}

/// The cars' G-buffer receiver's entry (rt_composite.rs `receiver_source`: `fs_rtg`'s input
/// and its shading call): with the switch, the triangle and barycentrics in, and the masks
/// found before `ag_shade` (car_wear.wgsl `ag_wear_shade`); as before without it.
pub(crate) fn receiver_entry() -> (&'static str, &'static str) {
    if active() {
        ("AgOut, @builtin(primitive_index) wear_prim: u32, @builtin(barycentric) wear_bary: vec3<f32>", "ag_wear_shade(in, wear_prim, wear_bary)")
    } else {
        ("AgOut", "ag_shade(in)")
    }
}

/// A whole agents' module with the switch: its `enable` first (no declaration may come
/// before one). Unchanged without the masks' code in it.
pub(crate) fn module(src: String) -> String {
    if active() && src.contains("fn ag_wear_begin(") { format!("enable primitive_index;\n{src}") } else { src }
}

/// Group 2's slots 10 (the masks, a 2D array) and 11 (the corner table), fragment only.
pub(crate) fn layout_entries() -> [wgpu::BindGroupLayoutEntry; 2] {
    let tex = |binding, sample_type, view_dimension| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture { sample_type, view_dimension, multisampled: false },
        count: None,
    };
    [
        tex(10, wgpu::TextureSampleType::Float { filterable: true }, wgpu::TextureViewDimension::D2Array),
        tex(11, wgpu::TextureSampleType::Uint, wgpu::TextureViewDimension::D2),
    ]
}

/// One of group 2's resources, kept to make the group again with the masks.
#[derive(Clone)]
pub(crate) enum Res {
    Buffer(wgpu::Buffer),
    View(wgpu::TextureView),
    Sampler(wgpu::Sampler),
}

/// A layout of group 2 the agents draw with (the agents' own; `--car-rt-maps`' cars'),
/// and its other resources.
pub(crate) struct Target {
    pub layout: wgpu::BindGroupLayout,
    pub base: Vec<(u32, Res)>,
    pub label: &'static str,
}

/// A masked body of the library.
#[derive(Clone)]
struct Body {
    id: String,
    model: u32,
    /// The finest mesh's opaque triangles.
    triangles: u32,
    runs: Vec<[u32; 3]>,
    /// (`--car-damage`) where its cut triangles lie (eo-agents `dent_stream::cut_at`).
    cuts: Vec<[u32; 4]>,
    maps: MaskFile,
    uv: MaskFile,
    /// An imported car's own folder (`masks::kit`); None: the fleet's.
    kit: Option<std::path::PathBuf>,
}

/// A body made ready on its thread.
struct Cooked {
    levels: Vec<Vec<u8>>,
    texels: Vec<[u32; 4]>,
}

#[derive(Default)]
struct State {
    /// The masked bodies' cars at the last upload: (body, position).
    seen: Vec<(usize, [f32; 3])>,
    asked: Vec<bool>,
    jobs: Option<(mpsc::Sender<(usize, Result<Cooked>)>, mpsc::Receiver<(usize, Result<Cooked>)>)>,
    /// The body in each layer of `masks`.
    layers: Vec<usize>,
    masks: Option<wgpu::Texture>,
    table: Vec<[u32; 4]>,
    groups: Vec<wgpu::BindGroup>,
    bytes: u64,
}

/// The masks' GPU side, beside `AgentsGpu`'s.
pub(crate) struct WearGpu {
    device: wgpu::Device,
    targets: Vec<Target>,
    bodies: Vec<Body>,
    /// The body of each model (None for an unmasked one).
    by_model: Vec<Option<usize>>,
    /// `TOP_MIP` when this was made.
    top: u32,
    state: Mutex<State>,
}

impl WearGpu {
    /// The two 1 x 1 stand-ins group 2's slots 10 and 11 hold without the masks (8 bytes).
    pub(crate) fn stand_ins(d: &wgpu::Device) -> [wgpu::TextureView; 2] {
        let make = |label, format| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let masks = make("car-wear-masks-stand-in", wgpu::TextureFormat::Rgba8Unorm);
        let table = make("car-wear-table-stand-in", wgpu::TextureFormat::R32Uint);
        [
            masks.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() }),
            table.create_view(&wgpu::TextureViewDescriptor { format: Some(wgpu::TextureFormat::R32Uint), ..Default::default() }),
        ]
    }

    /// The library's masked bodies (eo-agents `Meta::vehicle_masks`) that check out against
    /// the library: every finest opaque index in one run, and no glass of the finest mesh
    /// drawn without the blend flag (the shader tells the lists apart by it).
    pub(crate) fn new(device: &wgpu::Device, lib: &eo_agents::library::Library, targets: Vec<Target>) -> Self {
        let mut bodies = vec![];
        let mut by_model = vec![None; lib.models.len()];
        let masks = Masks::compiled().ok();
        for (id, vm) in &lib.meta.vehicle_masks {
            let checked = (|| -> Result<Body> {
                let model = lib.models.get(vm.model as usize).context("no such model")?;
                let mesh = lib.meshes.get(model.meshes[0] as usize).context("no finest mesh")?;
                let mut at = 0;
                for r in &vm.opaque {
                    ensure!(r[0] == at && r[1] % 3 == 0, "the opaque runs leave a gap at index {at}");
                    at += r[1];
                }
                let cuts = lib.dents.as_ref().map_or(&[][..], |d| d.cuts_of(vm.model)).to_vec();
                let drawn = mesh.index_count / 3;
                let first = cuts.partition_point(|c| c[0] < at / 3);
                ensure!(
                    cuts[first..].iter().map(|c| c[0]).eq(at / 3..drawn) && cuts.iter().all(|c| c[1] < at),
                    "the runs hold {at} of {} opaque indices, and the cut triangles are not the others",
                    mesh.index_count
                );
                let glass = &lib.indices[mesh.glass_first as usize..(mesh.glass_first + mesh.glass_count) as usize];
                ensure!(
                    glass.iter().all(|&i| {
                        let v = &lib.vertices[(mesh.base_vertex + i as i32) as usize];
                        lib.materials[(v.tag & 0xffff) as usize].flags & eo_agents::F_BLEND != 0
                    }),
                    "a glass triangle's material lacks the blend flag"
                );
                let kit = eo_agents::automotive::masks::kit::of_url(&vm.lod0_url)?;
                let (maps, uv) = match &kit {
                    Some(k) => k.mask_files().context("its kit has no masks")?,
                    None => masks.as_ref().and_then(|m| m.bodies.get(&vm.lod0_url)).map(|b| (&b.maps, &b.uv)).context("not in data/vehicle-masks.json")?,
                };
                Ok(Body { id: id.clone(), model: vm.model, triangles: drawn, runs: vm.opaque.clone(), cuts, maps: maps.clone(), uv: uv.clone(), kit: kit.as_ref().map(|k| k.dir.clone()) })
            })();
            match checked {
                Ok(b) => {
                    by_model[b.model as usize] = Some(bodies.len());
                    bodies.push(b);
                }
                Err(e) => eprintln!("car wear: {id} draws without its masks: {e:#}"),
            }
        }
        let state = State { asked: vec![false; bodies.len()], table: vec![[0; 4]; lib.models.len()], ..Default::default() };
        Self { device: device.clone(), targets, bodies, by_model, top: TOP_MIP.load(Ordering::Relaxed), state: Mutex::new(state) }
    }

    /// The masks' bytes on the GPU now (the corner table's included), and the bodies loaded
    /// of those the library holds.
    pub(crate) fn loaded(&self) -> (u64, usize, usize) {
        let s = self.state.lock().unwrap();
        (s.bytes, s.layers.len(), self.bodies.len())
    }

    /// (`AgentsGpu::upload`) Where the masked bodies' cars are this frame.
    pub(crate) fn see(&self, agents: &[eo_agents::GpuAgent]) {
        if !loads() || self.bodies.is_empty() {
            return;
        }
        let mut s = self.state.lock().unwrap();
        s.seen.clear();
        for a in agents {
            if let Some(&Some(b)) = self.by_model.get(a.model as usize) {
                s.seen.push((b, a.pos));
            }
        }
    }

    /// (`AgentsGpu::update`) Ask for the masks of each body with a car within `reach` of
    /// `eye`, and put on the GPU those made ready since.
    pub(crate) fn update(&self, queue: &wgpu::Queue, eye: glam::Vec3, reach: f32) {
        if !loads() || self.bodies.is_empty() {
            return;
        }
        let mut s = self.state.lock().unwrap();
        let s = &mut *s;
        // (the resident lab) every body's at once
        let near: Vec<usize> = if crate::lab::enabled() {
            (0..self.bodies.len()).collect()
        } else {
            s.seen.iter().filter(|(_, p)| glam::Vec3::from(*p).distance(eye) < reach).map(|(b, _)| *b).collect()
        };
        for b in near {
            if !s.asked[b] {
                s.asked[b] = true;
                let tx = s.jobs.get_or_insert_with(mpsc::channel).0.clone();
                let body = self.bodies[b].clone();
                std::thread::Builder::new()
                    .name("car-wear".into())
                    .spawn(move || {
                        let _ = tx.send((b, cook(&body)));
                    })
                    .expect("car wear thread");
            }
        }
        let ready: Vec<_> = s.jobs.as_ref().map(|(_, rx)| rx.try_iter().collect()).unwrap_or_default();
        if ready.is_empty() {
            return;
        }
        for (b, cooked) in ready {
            match cooked {
                Ok(c) => self.install(queue, s, b, c),
                Err(e) => eprintln!("car wear: {} draws without its masks: {e:#}", self.bodies[b].id),
            }
        }
        self.bind(queue, s);
    }

    /// Every masked body's masks now, on this thread (tests and captures: the frame after
    /// draws them all). Returns the bodies that failed, with why.
    pub(crate) fn preload(&self, queue: &wgpu::Queue) -> Vec<String> {
        if !loads() || self.bodies.is_empty() {
            return vec![];
        }
        let mut s = self.state.lock().unwrap();
        let s = &mut *s;
        let todo: Vec<usize> = (0..self.bodies.len()).filter(|&b| !s.asked[b]).collect();
        let cooked: Vec<(usize, Result<Cooked>)> = std::thread::scope(|sc| {
            let hs: Vec<_> = todo.iter().map(|&b| (b, sc.spawn(move || cook(&self.bodies[b])))).collect();
            hs.into_iter().map(|(b, h)| (b, h.join().expect("car wear thread"))).collect()
        });
        let mut failed = vec![];
        for (b, c) in cooked {
            s.asked[b] = true;
            match c {
                Ok(c) => self.install(queue, s, b, c),
                Err(e) => failed.push(format!("{}: {e:#}", self.bodies[b].id)),
            }
        }
        self.bind(queue, s);
        failed
    }

    /// One body's masks into a layer of its own (the array grows by one, copying the
    /// layers before), and its triangles into the table.
    fn install(&self, queue: &wgpu::Queue, s: &mut State, b: usize, c: Cooked) {
        let d = &self.device;
        let layer = s.layers.len() as u32;
        let capacity = s.masks.as_ref().map_or(0, |t| t.depth_or_array_layers());
        let levels = &c.levels[(self.top as usize).min(c.levels.len() - 1)..];
        let top = MASK_SIZE >> (c.levels.len() - levels.len());
        let mips = levels.len() as u32;
        if layer >= capacity {
            let grown = layer + 1;
            let tex = d.create_texture(&wgpu::TextureDescriptor {
                label: Some("car-wear-masks"),
                size: wgpu::Extent3d { width: top, height: top, depth_or_array_layers: grown },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Bc7RgbaUnorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            if let Some(old) = &s.masks {
                let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("car-wear-grow") });
                for mip in 0..mips {
                    let side = top >> mip;
                    enc.copy_texture_to_texture(
                        wgpu::TexelCopyTextureInfo { texture: old, mip_level: mip, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                        wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: mip, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                        wgpu::Extent3d { width: side, height: side, depth_or_array_layers: layer },
                    );
                }
                queue.submit([enc.finish()]);
            }
            s.masks = Some(tex);
        }
        let tex = s.masks.as_ref().unwrap();
        for (mip, bytes) in levels.iter().enumerate() {
            let side = top >> mip;
            queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: tex, mip_level: mip as u32, origin: wgpu::Origin3d { x: 0, y: 0, z: layer }, aspect: wgpu::TextureAspect::All },
                bytes,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(side / 4 * 16), rows_per_image: Some(side / 4) },
                wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
            );
        }
        s.layers.push(b);
        let body = &self.bodies[b];
        let first = s.table.len() as u32;
        s.table.extend_from_slice(&c.texels);
        s.table[body.model as usize] = [layer + 1, first, body.triangles, 0];
        eprintln!("car wear: {}'s masks in layer {layer} ({} triangles)", body.id, body.triangles);
    }

    /// The corner table to the GPU, and group 2 made again with it and the masks.
    fn bind(&self, queue: &wgpu::Queue, s: &mut State) {
        let Some(masks) = &s.masks else { return };
        let d = &self.device;
        let rows = (s.table.len() as u32).div_ceil(TABLE_WIDTH).max(1);
        let mut texels = s.table.clone();
        texels.resize((rows * TABLE_WIDTH) as usize, [0; 4]);
        let table = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("car-wear-table"),
            size: wgpu::Extent3d { width: TABLE_WIDTH, height: rows, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            table.as_image_copy(),
            bytemuck::cast_slice(&texels),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(TABLE_WIDTH * 16), rows_per_image: Some(rows) },
            wgpu::Extent3d { width: TABLE_WIDTH, height: rows, depth_or_array_layers: 1 },
        );
        let views = [
            masks.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() }),
            table.create_view(&Default::default()),
        ];
        s.groups = self.targets.iter().map(|t| group(d, t, &views)).collect();
        let level0 = (masks.width() as u64 / 4).pow(2) * 16;
        let chain: u64 = (0..masks.mip_level_count()).map(|m| level0 >> (2 * m)).sum();
        s.bytes = chain * masks.depth_or_array_layers() as u64 + texels.len() as u64 * 16;
        eprintln!("car wear: {} of {} masked bodies on the GPU, {:.1} MB", s.layers.len(), self.bodies.len(), s.bytes as f64 / 1e6);
    }

    /// Group 2 for `target` with the masks (None: none loaded, or the switch off; bind the
    /// group made with the stand-ins).
    pub(crate) fn group(&self, target: usize) -> Option<wgpu::BindGroup> {
        if !active() {
            return None;
        }
        self.state.lock().unwrap().groups.get(target).cloned()
    }

}

fn group(d: &wgpu::Device, t: &Target, views: &[wgpu::TextureView; 2]) -> wgpu::BindGroup {
    let mut entries: Vec<wgpu::BindGroupEntry<'_>> = t
        .base
        .iter()
        .map(|(binding, r)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: match r {
                Res::Buffer(b) => b.as_entire_binding(),
                Res::View(v) => wgpu::BindingResource::TextureView(v),
                Res::Sampler(s) => wgpu::BindingResource::Sampler(s),
            },
        })
        .collect();
    entries.push(wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&views[0]) });
    entries.push(wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(&views[1]) });
    d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(t.label), layout: &t.layout, entries: &entries })
}

/// A body's masks made ready: the BC7 chain (from the cache, else made and cached) and its
/// triangles' corners.
fn cook(body: &Body) -> Result<Cooked> {
    let root = match &body.kit {
        Some(dir) => dir.clone(),
        None => eo_agents::automotive::masks::root(&eo_data::DataPaths::discover()?.repo_root).context("no masks' folder this run")?,
    };
    let uv = body.uv.read(&root)?;
    let corners = eo_agents::automotive::masks::read_corners(&uv).with_context(|| body.uv.path.clone())?;
    let mut texels = vec![[0u32; 4]; body.triangles as usize];
    for &[start, count, corner] in &body.runs {
        ensure!((corner + count) as usize <= corners.len(), "{}: a run's corners pass the file's {}", body.uv.path, corners.len());
        for j in (0..count).step_by(3) {
            let c = (corner + j) as usize;
            texels[((start + j) / 3) as usize] = [corners[c], corners[c + 1], corners[c + 2], 0];
        }
    }
    // (`--car-damage`) a cut triangle's corners, between those of the triangle it was cut from
    let whole: Vec<[u32; 4]> = body.cuts.iter().map(|c| texels[c[1] as usize / 3]).collect();
    for (&cut, whole) in body.cuts.iter().zip(&whole) {
        let (tri, _, at) = eo_agents::automotive::dent_stream::cut_at(cut);
        let corner = |w: [f32; 3]| {
            let half = |shift: u32| (0..3).map(|k| w[k] * (whole[k] >> shift & 0xffff) as f32).sum::<f32>().round() as u32;
            half(0) | half(16) << 16
        };
        texels[tri as usize] = [corner(at[0]), corner(at[1]), corner(at[2]), 0];
    }
    let cache = eo_assets::default_cache_dir().join("vehicle-masks").join(format!("{}-{CACHE_VERSION}.bin", body.maps.sha256));
    let levels = match read_chain(&cache) {
        Some(levels) => levels,
        None => {
            let png = body.maps.read(&root)?;
            let rgba = decode(&png).with_context(|| body.maps.path.clone())?;
            let levels = bc7_chain(rgba);
            write_chain(&cache, &levels);
            levels
        }
    };
    Ok(Cooked { levels, texels })
}

pub(crate) fn decode(png: &[u8]) -> Result<Vec<u8>> {
    let mut dec = png::Decoder::new(std::io::Cursor::new(png));
    dec.set_transformations(png::Transformations::EXPAND);
    let mut reader = dec.read_info()?;
    let mut buf = vec![0; reader.output_buffer_size().context("PNG size")?];
    let info = reader.next_frame(&mut buf)?;
    ensure!(
        (info.width, info.height) == (MASK_SIZE, MASK_SIZE) && info.color_type == png::ColorType::Rgba && info.bit_depth == png::BitDepth::Eight,
        "is {}x{} {:?} {:?}, not {MASK_SIZE}x{MASK_SIZE} RGBA at 8 bits",
        info.width,
        info.height,
        info.color_type,
        info.bit_depth
    );
    buf.truncate(info.buffer_size());
    Ok(buf)
}

/// Mips by a 2 x 2 box down to `MIN_MIP`, each level BC7 (eo-assets `bc7_rgba`, strips on
/// threads: deterministic, as one call).
pub(crate) fn bc7_chain(rgba: Vec<u8>) -> Vec<Vec<u8>> {
    let mut levels = vec![];
    let mut level = rgba;
    let mut side = MASK_SIZE as usize;
    loop {
        levels.push(bc7_strips(&level, side));
        if side / 2 < MIN_MIP as usize {
            break;
        }
        let h = side / 2;
        let mut next = vec![0u8; h * h * 4];
        for y in 0..h {
            for x in 0..h {
                for c in 0..4 {
                    let at = |dx: usize, dy: usize| level[((2 * y + dy) * side + 2 * x + dx) * 4 + c] as u32;
                    next[(y * h + x) * 4 + c] = ((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1) + 2) / 4) as u8;
                }
            }
        }
        level = next;
        side = h;
    }
    levels
}

pub(crate) fn bc7_strips(rgba: &[u8], side: usize) -> Vec<u8> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 8);
    let rows = (side / 4).div_ceil(threads) * 4;
    if side < 64 || rows >= side {
        return eo_assets::bc::bc7_rgba(rgba, side as u32, side as u32);
    }
    std::thread::scope(|s| {
        let hs: Vec<_> = rgba
            .chunks(rows * side * 4)
            .map(|strip| s.spawn(move || eo_assets::bc::bc7_rgba(strip, side as u32, (strip.len() / (side * 4)) as u32)))
            .collect();
        hs.into_iter().flat_map(|h| h.join().expect("bc7 strip")).collect()
    })
}

pub(crate) fn read_chain(path: &Path) -> Option<Vec<Vec<u8>>> {
    let bytes = std::fs::read(path).ok()?;
    let mut levels = vec![];
    let mut at = 0;
    let mut side = MASK_SIZE as usize;
    while side >= MIN_MIP as usize {
        let n = (side / 4) * (side / 4) * 16;
        levels.push(bytes.get(at..at + n)?.to_vec());
        at += n;
        side /= 2;
    }
    (at == bytes.len()).then_some(levels)
}

pub(crate) fn write_chain(path: &Path, levels: &[Vec<u8>]) {
    let tmp: PathBuf = path.with_extension("tmp");
    let ok = path.parent().is_some_and(|p| std::fs::create_dir_all(p).is_ok()) && std::fs::write(&tmp, levels.concat()).is_ok() && std::fs::rename(&tmp, path).is_ok();
    if !ok {
        eprintln!("car wear: could not cache {}", path.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn car_wear_chain_ends_at_one_block_and_reads_back() {
        let n: usize = (0..).map(|m| MASK_SIZE as usize >> m).take_while(|&s| s >= MIN_MIP as usize).count();
        assert_eq!(n, 11, "4096 down to 4");
        let levels: Vec<Vec<u8>> = (0..n).map(|m| vec![m as u8; ((MASK_SIZE as usize >> m) / 4).pow(2) * 16]).collect();
        let dir = std::env::temp_dir().join(format!("car-wear-chain-{}", std::process::id()));
        let path = dir.join("x.bin");
        write_chain(&path, &levels);
        assert_eq!(read_chain(&path), Some(levels));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn car_wear_source_is_unchanged_without_the_switch() {
        set_car_wear(false);
        let src = "struct AgOut {\n    // CAR_WEAR_OUT\n};\n".to_string();
        assert_eq!(source(src.clone()), src);
        assert_eq!(module(src.clone()), src);
    }
}
