//! A small camera-local window onto stable habitat tiles across the SF sea.
//! Model buffers are permanent. Only a tile crossing uploads new placements.
pub mod field;
mod materials;
pub(crate) mod canopy;
pub mod blades;
pub mod piles;
pub mod ripples;
pub mod reef_life;
pub mod kelp_forest;
pub mod fish;
use crate::{GpuContext, camera::Camera, look};
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use field::{Instance, KINDS, RING, Sampler, TILE};
use glam::{Vec2, Vec3};
use std::{collections::HashMap, ops::Range, path::Path, sync::Mutex};
use wgpu::util::DeviceExt;

/// The underwater environment's opt-in parts (`LookOptions::habitat_env`),
/// each off until reviewed under the visual gate: fouled piles under the
/// waterfront's piers (`--pier-piles`), kelp that varies plant by plant and
/// leans with the tide (`--kelp-variety`), fish that give way to the diver
/// (`--fish-flight`), and ripples sized by the waves working the bed
/// (`--bed-ripples`), the reef's rock families and the life on them
/// (`--reef-life`, `--bay-bed-life`, `reef_life`), and a bull-kelp forest in
/// place of the older kelp forms (`--kelp-forest`, `kelp_forest`). With none
/// of them the habitat draws as before.
pub const ENV_PIER_PILES: u32 = 1;
pub const ENV_KELP_VARIETY: u32 = 2;
pub const ENV_FISH_FLIGHT: u32 = 4;
pub const ENV_BED_RIPPLES: u32 = 8;
/// (`--reef-life`) Pacific rock families with the life on them (`reef_life`).
pub const ENV_REEF_LIFE: u32 = 16;
/// (`--bay-bed-life`) The Bay's near-shore rock and bed dressed (`reef_life`).
pub const ENV_BAY_BED_LIFE: u32 = 32;
/// (`--kelp-forest`) The bull-kelp forest in place of the older kelp forms (`kelp_forest`).
pub const ENV_KELP_FOREST: u32 = 64;
/// (`--fish-life`) Reef, kelp-bed and Bay fish species with their own swimming
/// (`fish`): the habitat's fish kinds move to it.
pub const ENV_FISH_LIFE: u32 = 128;
/// (`--harbor-seals`, with `--fish-life`) now and then a harbor seal passes a
/// diver at the Pacific sites (`fish::Pass`).
pub const ENV_HARBOR_SEALS: u32 = 256;
/// The parts' switches in bit order: `--<name>` turns one on, `--no-<name>` off (the last wins).
pub const ENV_SWITCHES: [&str; 9] =
    ["pier-piles", "kelp-variety", "fish-flight", "bed-ripples", "reef-life", "bay-bed-life", "kelp-forest", "fish-life", "harbor-seals"];

/// The `reef_life` regions these parts ask for.
fn reef_life_regions(env: u32) -> u32 {
    (if env & ENV_REEF_LIFE != 0 { reef_life::REGION_PACIFIC } else { 0 }) | (if env & ENV_BAY_BED_LIFE != 0 { reef_life::REGION_BAY } else { 0 })
}

// Sediment coverage is part of wave optics. Store the opt-out so the
// default environment bit mask remains zero, including in the play look.
const ENV_NO_SEDIMENT_BLEND: u32 = 1 << ENV_SWITCHES.len();

fn env_switch(arg: &str) -> Option<(u32, bool)> {
    let (name, off) = match arg.strip_prefix("--no-") {
        Some(name) => (name, true),
        None => (arg.strip_prefix("--")?, false),
    };
    if name == "sediment-blend" {
        return Some((ENV_NO_SEDIMENT_BLEND, off));
    }
    let i = ENV_SWITCHES.iter().position(|&n| n == name)?;
    Some((1 << i, !off))
}

/// Whether the command line names one of the habitat switches.
pub fn is_env_switch(arg: &str) -> bool {
    env_switch(arg).is_some()
}

/// The parts a command line asks for.
pub fn env_from_args(raw: &[String]) -> u32 {
    let mut bits = 0;
    for (bit, on) in raw.iter().filter_map(|a| env_switch(a)) {
        if on {
            bits |= bit;
        } else {
            bits &= !bit;
        }
    }
    bits
}

/// How far a school keeps from the diver before it gives way (m). INFERRED
/// within the flight initiation distances measured for reef fishes
/// approached by a diver, about 1 to 5 m (Januchowski-Hartley et al. 2011,
/// "Fear of fishers: human predation explains behavioral changes in coral
/// reef fishes", PLoS ONE 6(8), e22761).
pub const FLIGHT_REACH_M: f32 = 2.6;
/// The threat the fish read lags the diver by this time constant (s):
/// a school reacts to the approach, not to each stroke. INFERRED.
pub const FLIGHT_LAG_S: f32 = 0.45;
/// The tidal current outside the Gate as a share of the Gate's own (the
/// strait narrows the flow; NOAA SFB1203 sits inside it). INFERRED.
pub const COAST_CURRENT_SHARE: f32 = 0.5;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vertex {
    pos: [f32; 3],
    normal: [f32; 3],
    color: [u8; 4],
    /// A kelp blade's attachment (mesh units) and its number in its mesh
    /// counted from 1 (`blades::measure`, `--kelp-variety`); 0 elsewhere.
    blade: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct View {
    vp: [[f32; 4]; 4],
    eye_time: [f32; 4],
    /// The threat the fish read (`--fish-flight`): the diver's lagged
    /// position, w the flight reach (0: none).
    diver: [f32; 4],
    /// The diver's smoothed velocity (m/s).
    drift: [f32; 4],
    /// The tidal current over the habitat (m/s, x and z; `--kelp-variety`).
    current: [f32; 4],
    /// The ripple lattice's first node (x, z) and its spacing (`--bed-ripples`).
    ripple_origin: [f32; 4],
    ripples: [[f32; 4]; ripples::SIDE * ripples::SIDE],
}

/// The diver as the fish see it: a lagged position and its velocity.
#[derive(Clone, Copy)]
struct Diver {
    at: Vec3,
    velocity: Vec3,
    clock: f64,
}

struct Draw {
    indices: Range<u32>,
    instances: Range<u32>,
}
struct Window {
    cell: Option<(i32, i32)>,
    canopy_bands: u8,
    /// The lower corner of the window the canopy map in the texture covers.
    canopy_origin: Vec2,
    /// (`--kelp-forest`) the next canopy map, made over a few frames.
    canopy_job: Option<canopy::Job>,
    visible: bool,
    groups: [Draw; KINDS.len()],
    /// The fouled piles (`--pier-piles`) after every habitat kind.
    piles: Draw,
    sediment_indices: u32,
    bed: Vec<Vertex>,
    tiles: HashMap<(i32, i32), [Vec<Instance>; KINDS.len()]>,
    pile_tiles: HashMap<(i32, i32), Vec<Instance>>,
    ripple_origin: [i32; 2],
    ripples: Vec<[f32; 4]>,
    /// Where the player's body is, when play gives it (else the camera is the diver).
    body: Option<Vec3>,
    diver: Option<Diver>,
}
#[derive(Clone, Copy)]
pub(crate) struct HabitatView {
    pub wet: bool,
    pub canopy_bands: u8,
    /// Where the canopy map lies: its lower corner (x, z) in the world.
    pub canopy_origin: Vec2,
}

/// The stones the habitat draws, as a body meets them (eo-player's swimmer,
/// `--swim-rocks`): each stone kind's mesh bounds (local, min and max; zero
/// for a kind not drawn) and the switches that place them, so the stones of
/// a tile are the window's (`stones`).
#[derive(Clone, Copy, Debug)]
pub struct StoneForms {
    pub bounds: [(glam::Vec3, glam::Vec3); KINDS.len()],
    reef: bool,
    rock_aprons: bool,
    /// (`--reef-life`) the reef's added outcrops are solid too.
    reef_outcrops: bool,
}

/// One drawn stone: its kind, instance (place, yaw, scale) and mesh bounds (local).
#[derive(Clone, Copy, Debug)]
pub struct Stone {
    pub kind: usize,
    pub instance: Instance,
    pub min: glam::Vec3,
    pub max: glam::Vec3,
}

/// The stones (`materials::STONE_KINDS`) the window draws in tile (x, z):
/// the same placement calls, in the same order, as `OceanLife::update`.
pub fn stones(forms: &StoneForms, sampler: &Sampler, x: i32, z: i32) -> Vec<Stone> {
    let mut groups: [Vec<Instance>; KINDS.len()] = Default::default();
    field::populate(x, z, sampler, &mut groups);
    if forms.reef {
        field::reef(x, z, sampler, &mut groups);
        if forms.rock_aprons {
            field::rock_aprons(x, z, sampler, &mut groups);
        }
    }
    let mut out = vec![];
    for kind in materials::STONE_KINDS {
        let (min, max) = forms.bounds[kind];
        if min == max {
            continue;
        }
        out.extend(groups[kind].iter().map(|&instance| Stone { kind, instance, min, max }));
    }
    if forms.reef_outcrops {
        let anchors: Vec<Instance> = groups[14].iter().chain(&groups[15]).copied().collect();
        out.extend(
            reef_life::outcrop_stones(x, z, sampler, &anchors)
                .into_iter()
                .map(|(instance, min, max)| Stone { kind: field::BOULDER, instance, min, max }),
        );
    }
    out
}

impl OceanLife {
    /// (the resident lab) The scene's draw built again from the shader sources in force.
    pub(crate) fn lab_pipe_build(&self) -> Option<wgpu::RenderPipeline> {
        self.lab.as_ref().map(|b| b())
    }

    /// (the resident lab) Draw with `p` from now on; returns the pipeline drawn with until now.
    pub(crate) fn lab_pipe_swap(&mut self, p: wgpu::RenderPipeline) -> wgpu::RenderPipeline {
        std::mem::replace(&mut self.pipeline, p)
    }
}

pub struct OceanLife {
    reef: bool,
    materials: Option<materials::Materials>,
    rock_extent: [glam::Vec3; KINDS.len()],
    /// (`--swim-rocks`) each stone kind's mesh bounds (`StoneForms`).
    stone_bounds: [(glam::Vec3, glam::Vec3); KINDS.len()],
    coastal_habitat: bool,
    vary_kelp: bool,
    rock_aprons: bool,
    leaf_area: [Vec<canopy::LeafArea>; 4],
    /// `LookOptions::habitat_env`: the opt-in parts drawn.
    env: u32,
    piles: Option<piles::Piles>,
    /// (`--reef-life`, `--bay-bed-life`) the rock families and attached life.
    reef_life: Option<reef_life::ReefLife>,
    /// (`--kelp-forest`) the bull-kelp forest and its far layer.
    kelp: Option<kelp_forest::KelpForest>,
    /// (`--fish-life`) the fish and their pipeline.
    fish: Option<fish::FishLife>,
    sampler: Sampler,
    pipeline: wgpu::RenderPipeline,
    /// (the resident lab) the scene's draw's builder, kept.
    lab: crate::lab::Builder<wgpu::RenderPipeline>,
    group: wgpu::BindGroup,
    view: wgpu::Buffer,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    instances: wgpu::Buffer,
    sediment: wgpu::Buffer,
    sediment_indices: wgpu::Buffer,
    sediment_instance: wgpu::Buffer,
    window: Mutex<Window>,
}
const BED_SIDE: usize = 43;
const MAX_INSTANCES: usize = 8192;

impl OceanLife {
    pub fn new(
        ctx: &GpuContext,
        look: &look::LookGpu,
        samples: u32,
        root: &Path,
        sampler: Sampler,
        pier_piles: Option<&eo_landmarks::waterfront::PierPiles>,
    ) -> Result<Self> {
        let env = look.options.habitat_env;
        let dir = root.join("public/assets/ocean");
        let load = |stem: &str| -> Result<gltf::Gltf> {
            let source: eo_assets::AssetRef = serde_json::from_slice(&std::fs::read(
                dir.join(format!("{stem}.provenance.json")),
            )?)?;
            let bytes = eo_assets::glb::read_verified(&source.path(root), &source)?;
            Ok(gltf::Gltf::from_slice(&bytes)?)
        };
        let native = load("sf-habitat")?;
        let reef = look
            .options
            .ocean_reef
            .then(|| load("reef-forms"))
            .transpose()?;
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut ranges = Vec::new();
        let mut leaf_area = std::array::from_fn(|_| Vec::new());
        let mut rock_extent = [glam::Vec3::ZERO; KINDS.len()];
        let mut stone_bounds = [(glam::Vec3::ZERO, glam::Vec3::ZERO); KINDS.len()];
        for (kind, base_name) in KINDS.iter().copied().enumerate() {
            if ((21..field::LEDGE).contains(&kind) && !look.options.reef_kelp)
                || (kind >= field::LEDGE && !look.options.reef_rocks)
            {
                ranges.push(0..0);
                continue;
            }
            let name = match base_name {
                "eelgrass" if look.options.coastal_habitat => "eelgrass-shoots",
                "bull-kelp" if look.options.coastal_habitat => "bull-kelp-crown",
                "kelp-column" if look.options.dive_detail => "coastal-kelp",
                _ => base_name,
            };
            let glb = if kind < field::CORE_KINDS && !matches!(name, "eelgrass-shoots" | "bull-kelp-crown") {
                &native
            } else if let Some(library) = &reef {
                library
            } else {
                ranges.push(0..0);
                continue;
            };
            let mesh = glb
                .meshes()
                .find(|m| m.name() == Some(name))
                .with_context(|| format!("missing habitat mesh {name}"))?;
            let start = indices.len() as u32;
            for p in mesh.primitives() {
                let reader = p.reader(|_| glb.blob.as_deref());
                let pos = reader.read_positions().context("habitat positions")?;
                let norm = reader.read_normals().context("habitat normals")?;
                let rgba = reader
                    .read_colors(0)
                    .context("habitat vertex pigment")?
                    .into_rgba_u8();
                ensure!(
                    pos.len() == norm.len() && norm.len() == rgba.len(),
                    "invalid habitat vertex attributes"
                );
                let base = vertices.len() as u32;
                let nv = pos.len() as u32;
                vertices.extend(
                    pos.zip(norm)
                        .zip(rgba)
                        .map(|((pos, normal), color)| Vertex { pos, normal, color, blade: [0.; 4] }),
                );
                let local: Vec<u32> = reader.read_indices().context("habitat indices")?.into_u32().collect();
                for &id in &local {
                    ensure!(id < nv, "invalid habitat index");
                    indices.push(base + id);
                }
                if env & ENV_KELP_VARIETY != 0 && (field::CROWN_KINDS.contains(&kind) || kind == 19) {
                    let mesh = &mut vertices[base as usize..];
                    let positions: Vec<[f32; 3]> = mesh.iter().map(|v| v.pos).collect();
                    let codes: Vec<u8> = mesh.iter().map(|v| v.color[3]).collect();
                    for (v, b) in mesh.iter_mut().zip(blades::measure(&positions, &codes, &local)) {
                        v.blade = b;
                    }
                }
            }
            if materials::STONE_KINDS.contains(&kind) && indices.len() > start as usize {
                let (mut lo, mut hi) = (glam::Vec3::splat(f32::MAX), glam::Vec3::splat(f32::MIN));
                for &index in &indices[start as usize..] {
                    let v = glam::Vec3::from(vertices[index as usize].pos);
                    (lo, hi) = (lo.min(v), hi.max(v));
                }
                stone_bounds[kind] = (lo, hi);
            }
            if look.options.reef_materials && materials::STONE_KINDS.contains(&kind) {
                for &index in &indices[start as usize..] {
                    rock_extent[kind] = rock_extent[kind].max(glam::Vec3::from(vertices[index as usize].pos).abs());
                }
            }
            if look.options.reef_canopy_light
                && let Some(form) = field::CROWN_KINDS.iter().position(|k| *k == kind)
            {
                leaf_area[form] = canopy::measure(&vertices, &indices[start as usize..]);
            }
            ranges.push(start..indices.len() as u32);
        }
        // The unit pile (`--pier-piles`) after the Blender library.
        let piles = (env & ENV_PIER_PILES != 0).then(|| pier_piles.map(piles::Piles::new)).flatten();
        // (`--fish-life`) the fish library after the habitat's meshes; the stones' triangles for resting fish.
        let fish_meshes = if env & ENV_FISH_LIFE != 0 {
            let meshes = fish::load_meshes(&load("fish-life")?, &ranges, &mut vertices, &mut indices)?;
            let tris = (0..KINDS.len())
                .map(|kind| {
                    if !materials::STONE_KINDS.contains(&kind) {
                        return vec![];
                    }
                    let corner = |i: u32| Vec3::from(vertices[i as usize].pos);
                    indices[ranges[kind].start as usize..ranges[kind].end as usize]
                        .chunks_exact(3)
                        .map(|t| [corner(t[0]), corner(t[1]), corner(t[2])])
                        .collect()
                })
                .collect();
            Some((meshes, tris))
        } else {
            None
        };
        let pile_range = if piles.is_some() {
            let (pos, nrm, idx) = piles::mesh();
            let base = vertices.len() as u32;
            let start = indices.len() as u32;
            vertices.extend(pos.into_iter().zip(nrm).map(|(pos, normal)| Vertex { pos, normal, color: [255; 4], blade: [0.; 4] }));
            indices.extend(idx.into_iter().map(|i| base + i));
            start..indices.len() as u32
        } else {
            0..0
        };
        let kelp_on = env & ENV_KELP_FOREST != 0 && reef.is_some() && look.options.coastal_habitat && look.options.reef_kelp;
        let d = &ctx.device;
        let fixed = |name, contents, usage| {
            d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(name),
                contents,
                usage,
            })
        };
        let dynamic = |name, size, usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(name),
                size,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let view = dynamic(
            "ocean view",
            size_of::<View>() as u64,
            wgpu::BufferUsages::UNIFORM,
        );
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ocean habitat view"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ocean habitat view"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: view.as_entire_binding(),
            }],
        });
        let materials = look.options.reef_materials.then(|| materials::Materials::new(ctx,root)).transpose()?;
        let mut layouts = vec![Some(&layout), Some(look.main_bind_group_layout())];
        if let Some(m) = &materials { layouts.push(Some(&m.layout)); }
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("marine life"),
            bind_group_layouts: &layouts,
            immediate_size: 0,
        });
        let regions = reef_life_regions(env);
        // (the resident lab keeps this builder to build the scene's draw again; the reef life,
        // kelp and fish keep theirs)
        let ((shader, pipeline), lab) = {
            let (d, pl, mat_src, opts, piles_on, samples) = (d.clone(), pl.clone(), materials.as_ref().map(|m| m.shader.clone()), look.options, piles.is_some(), samples);
            crate::lab::built(move || {
        let d = &d;
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("marine life"),
            source: wgpu::ShaderSource::Wgsl(
                (shader_source(mat_src.as_deref(), &opts, piles_on, kelp_on)
                    + &if regions != 0 { reef_life::shader() } else { String::new() })
                    .into(),
            ),
        });
        let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor{
            label:Some("marine life in the opaque underwater scene"),layout:Some(&pl),
            vertex:wgpu::VertexState{module:&shader,entry_point:Some("vs"),compilation_options:Default::default(),
                buffers:&[
                    Some(wgpu::VertexBufferLayout{array_stride:size_of::<Vertex>() as u64,step_mode:wgpu::VertexStepMode::Vertex,attributes:&wgpu::vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Unorm8x4,6=>Float32x4]}),
                    Some(wgpu::VertexBufferLayout{array_stride:size_of::<Instance>() as u64,step_mode:wgpu::VertexStepMode::Instance,attributes:&wgpu::vertex_attr_array![3=>Float32x4,4=>Float32x4,5=>Float32x4]})]},
            fragment:Some(wgpu::FragmentState{module:&shader,entry_point:Some("fs"),compilation_options:Default::default(),targets:&[Some(wgpu::ColorTargetState{format:look::HDR_FORMAT,blend:sediment_blend(&opts),write_mask:wgpu::ColorWrites::ALL})]}),
            primitive:wgpu::PrimitiveState::default(),depth_stencil:Some(wgpu::DepthStencilState{format:crate::DEPTH_FORMAT,depth_write_enabled:Some(true),depth_compare:Some(wgpu::CompareFunction::GreaterEqual),stencil:Default::default(),bias:Default::default()}),
            multisample:wgpu::MultisampleState{count:samples,..Default::default()},multiview_mask:None,cache:None});
        (shader, pipeline)
            })
        };
        let lab = lab.map(|b| Box::new(move || b().1) as Box<dyn Fn() -> wgpu::RenderPipeline + Send + Sync>);
        let reef_life = (regions != 0)
            .then(|| -> Result<_> {
                reef_life::ReefLife::new(ctx, &load("reef-life")?, &pl, &shader, samples, regions, stone_bounds)
            })
            .transpose()?;
        // (`--kelp-forest`) anchor holdfasts to Franciscan reef_life rocks when `--reef-life` is also active.
        let kelp = kelp_on
            .then(|| {
                let bounds = kelp_forest::ROCK_KINDS.map(|k| stone_bounds[k]);
                let anchor = reef_life.as_ref().filter(|l| l.forms.regions & reef_life::REGION_PACIFIC != 0).map(|l| kelp_forest::ReefAnchor {
                    original: l.forms.original,
                    regions: l.forms.regions,
                    tris: l.rock_tris(),
                });
                kelp_forest::KelpForest::new(ctx, root, [ranges[14].clone(), ranges[15].clone()], bounds, true, look.options.reef_rocks, anchor)
            })
            .transpose()?;
        let fish = fish_meshes.map(|(meshes, tris)| {
            let reef_tris = reef_life.as_ref().map_or_else(|| std::sync::Arc::new(Vec::new()), reef_life::ReefLife::rock_tris);
            fish::FishLife::new(ctx, look, samples, meshes, fish::StoneMeshes { tris, reef_tris }, env & ENV_HARBOR_SEALS != 0)
        });
        let bed_inst = Instance {
            at: [0.; 4],
            shape: [1., 1., 1., 0.],
            traits: [255., 0., 0., 1.],
        };
        Ok(Self {
            reef: reef.is_some(),
            materials,
            rock_extent,
            stone_bounds,
            coastal_habitat: look.options.coastal_habitat,
            vary_kelp: look.options.reef_kelp,
            rock_aprons: look.options.reef_rocks,
            leaf_area,
            env,
            piles,
            reef_life,
            kelp,
            fish,
            sampler,
            pipeline,
            lab,
            group,
            view,
            vertices: fixed(
                "Blender habitat vertices",
                bytemuck::cast_slice(&vertices),
                wgpu::BufferUsages::VERTEX,
            ),
            indices: fixed(
                "Blender habitat indices",
                bytemuck::cast_slice(&indices),
                wgpu::BufferUsages::INDEX,
            ),
            instances: dynamic(
                "nearby habitat instances",
                (MAX_INSTANCES * size_of::<Instance>()) as u64,
                wgpu::BufferUsages::VERTEX,
            ),
            sediment: dynamic(
                "nearby sea floor",
                (BED_SIDE * BED_SIDE * size_of::<Vertex>()) as u64,
                wgpu::BufferUsages::VERTEX,
            ),
            sediment_indices: dynamic(
                "wet floor triangles",
                ((BED_SIDE - 1).pow(2) * 6 * 4) as u64,
                wgpu::BufferUsages::INDEX,
            ),
            sediment_instance: fixed(
                "sea floor placement",
                bytemuck::bytes_of(&bed_inst),
                wgpu::BufferUsages::VERTEX,
            ),
            window: Mutex::new(Window {
                cell: None,
                canopy_bands: 0,
                canopy_origin: Vec2::ZERO,
                canopy_job: None,
                visible: false,
                sediment_indices: 0,
                bed: Vec::new(),
                tiles: HashMap::new(),
                pile_tiles: HashMap::new(),
                groups: std::array::from_fn(|i| Draw {
                    indices: ranges[i].clone(),
                    instances: 0..0,
                }),
                piles: Draw { indices: pile_range, instances: 0..0 },
                ripple_origin: [0; 2],
                ripples: vec![[0.; 4]; ripples::SIDE * ripples::SIDE],
                body: None,
                diver: None,
            }),
        })
    }

    /// (`--fish-life`) how many fish the window holds, and per species how many the last frame drew.
    pub fn fish_census(&self) -> Option<fish::Census> {
        self.fish.as_ref().map(fish::FishLife::census)
    }

    /// How many piles the corridor holds (`--pier-piles`; 0 without).
    pub fn pile_count(&self) -> usize {
        self.piles.as_ref().map_or(0, piles::Piles::count)
    }

    /// Where the player's body is (play), the diver the fish give way to;
    /// None: the camera is the diver (the benches, captures and clips).
    pub fn set_body(&self, at: Option<Vec3>) {
        self.window.lock().unwrap().body = at;
    }

    pub fn texture_bytes(&self) -> u64 { self.materials.as_ref().map_or(0, |m| m.bytes) }

    /// The stones' forms and placement switches (`stones`).
    pub fn stone_forms(&self) -> StoneForms {
        StoneForms {
            bounds: self.stone_bounds,
            reef: self.reef,
            rock_aprons: self.reef && self.coastal_habitat && self.rock_aprons,
            reef_outcrops: self.reef_life.as_ref().is_some_and(|l| l.forms.regions & reef_life::REGION_PACIFIC != 0),
        }
    }

    pub(crate) fn update(&self, q: &wgpu::Queue, cam: &Camera, clock: f64, canopy_map: Option<&wgpu::Texture>, look: &look::LookGpu) -> HabitatView {
        let mut w = self.window.lock().unwrap();
        let p = Vec2::new(cam.eye.x, cam.eye.z);
        let column = (cam.eye.y < field::SEA + 4.)
            .then(|| (self.sampler)(p))
            .flatten();
        let wet = column.is_some_and(|s| s.shore > 0. && cam.eye.y > s.floor - 1.);
        w.visible = column.is_some_and(|s| s.shore > -12. && cam.eye.y > s.floor - 1.);
        if !w.visible {
            w.diver = None;
            return HabitatView { wet, canopy_bands: 0, canopy_origin: w.canopy_origin };
        }
        let diver = (self.env & ENV_FISH_FLIGHT != 0).then(|| {
            let threat = w.body.unwrap_or(cam.eye);
            let d = match w.diver {
                Some(d) if clock >= d.clock && clock - d.clock < 1.0 && d.at.distance(threat) < 12. => {
                    let dt = (clock - d.clock) as f32;
                    let k = 1. - (-dt / FLIGHT_LAG_S).exp();
                    let at = d.at + (threat - d.at) * k;
                    let v = if dt > 1e-4 { (at - d.at) / dt } else { d.velocity };
                    Diver { at, velocity: d.velocity + (v - d.velocity) * k, clock }
                }
                _ => Diver { at: threat, velocity: Vec3::ZERO, clock },
            };
            w.diver = Some(d);
            d
        });
        let current = if self.env & ENV_KELP_VARIETY != 0 || self.kelp.is_some() {
            // The flood runs toward the station's axis (compass, toward); the ebb back.
            let speed = eo_water::climate::tidal_current(eo_look::sun::day_of_year(), look.time_of_day()) as f32 * COAST_CURRENT_SHARE;
            let toward = (eo_water::climate::current_axis_deg() as f32).to_radians();
            [speed * toward.sin(), 0., -speed * toward.cos(), 0.]
        } else {
            [0.; 4]
        };
        let cell = (p / TILE).floor().as_ivec2();
        let smooth_step = w.cell.is_some_and(|(ox, oz)| (ox - cell.x).abs().max((oz - cell.y).abs()) == 1);
        if w.cell != Some((cell.x, cell.y)) {
            self.rebuild(&mut w, q, cell, canopy_map, look);
        }
        if let (Some(job), Some(texture)) = (&mut w.canopy_job, canopy_map) {
            if let Some((bands, origin)) = job.step(q, texture) {
                (w.canopy_bands, w.canopy_origin) = (bands, origin);
                w.canopy_job = None;
            }
        }
        let job_busy = smooth_step || w.canopy_job.is_some();
        if let Some(kelp) = &self.kelp {
            kelp.update(q, cam, &self.sampler, job_busy);
            if let Some(life) = &self.reef_life {
                life.step_far(q, &self.sampler, self.reef, self.coastal_habitat && self.rock_aprons, if job_busy { 0 } else { 1 });
            }
        }
        if let Some(f) = &self.fish {
            let piles = |x, z| self.piles.as_ref().map_or_else(Vec::new, |p| p.instances(x, z, &self.sampler));
            let get_reef = |x, z, groups: &[Vec<Instance>; KINDS.len()], in_window: bool| -> Vec<Stone> {
                let Some(life) = &self.reef_life else { return Vec::new() };
                let rocks = if in_window {
                    life.window_rocks(x, z).unwrap_or_default()
                } else {
                    reef_life::tile_rocks(x, z, groups, &self.sampler, &life.forms)
                };
                rocks.iter().map(fish::stone_of_reef_rock).collect()
            };
            let reef_cb: Option<&dyn Fn(i32, i32, &[Vec<Instance>; KINDS.len()], bool) -> Vec<Stone>> =
                self.reef_life.as_ref().map(|_| &get_reef as _);
            f.rebuild(cell, &self.stone_forms(), &self.sampler, &w.tiles, &piles, reef_cb, job_busy);
            f.prepare(q, cam, clock, diver.map(|d| (d.at, d.velocity)), column);
        }
        let mut view = View {
            vp: cam.view_proj().to_cols_array_2d(),
            eye_time: [cam.eye.x, cam.eye.y, cam.eye.z, (clock % 4096.) as f32],
            diver: diver.map_or([0.; 4], |d| [d.at.x, d.at.y, d.at.z, FLIGHT_REACH_M]),
            drift: diver.map_or([0.; 4], |d| [d.velocity.x, d.velocity.y, d.velocity.z, 0.]),
            current,
            ripple_origin: [w.ripple_origin[0] as f32, w.ripple_origin[1] as f32, ripples::NODE_M, 0.],
            ripples: [[0.; 4]; ripples::SIDE * ripples::SIDE],
        };
        view.ripples.copy_from_slice(&w.ripples);
        q.write_buffer(&self.view, 0, bytemuck::bytes_of(&view));
        HabitatView { wet, canopy_bands: w.canopy_bands, canopy_origin: w.canopy_origin }
    }

    /// A new tile under the eye: the window's placements, its bed and lattice.
    fn rebuild(&self, w: &mut Window, q: &wgpu::Queue, cell: glam::IVec2, canopy_map: Option<&wgpu::Texture>, look: &look::LookGpu) {
        w.tiles
            .retain(|&(x, z), _| (x - cell.x).abs() <= RING && (z - cell.y).abs() <= RING);
        w.pile_tiles
            .retain(|&(x, z), _| (x - cell.x).abs() <= RING && (z - cell.y).abs() <= RING);
        for z in cell.y - RING..=cell.y + RING {
            for x in cell.x - RING..=cell.x + RING {
                w.tiles.entry((x, z)).or_insert_with(|| {
                    let mut groups = Default::default();
                    field::populate(x, z, &self.sampler, &mut groups);
                    if self.reef {
                        field::reef(x, z, &self.sampler, &mut groups);
                        if self.coastal_habitat {
                            field::coastal_canopy(&mut groups);
                            if self.vary_kelp {
                                field::vary_crowns(x, z, &mut groups);
                                if self.env & ENV_KELP_VARIETY != 0 {
                                    field::stagger_crowns(x, z, &mut groups);
                                }
                            }
                            if self.kelp.is_some() {
                                // (`--kelp-forest`) the forest stands in for the older kelp forms.
                                for kind in kelp_forest::REPLACED {
                                    groups[kind].clear();
                                }
                            }
                            if self.rock_aprons {
                                field::rock_aprons(x, z, &self.sampler, &mut groups);
                            }
                            field::coastal_grass(x, z, &self.sampler, &mut groups[3]);
                        }
                    }
                    if let Some(life) = &self.reef_life {
                        life.claim(x, z, &mut groups, &self.sampler);
                    }
                    groups
                });
                if let Some(piles) = &self.piles {
                    w.pile_tiles.entry((x, z)).or_insert_with(|| piles.instances(x, z, &self.sampler));
                }
            }
        }
        // Emit tiles in world order so a boundary crossing never reshuffles overlapping draws.
        let mut all = Vec::new();
        for i in 0..KINDS.len() {
            let start = all.len() as u32;
            for z in cell.y - RING..=cell.y + RING {
                for x in cell.x - RING..=cell.x + RING {
                    all.extend_from_slice(&w.tiles[&(x, z)][i]);
                }
            }
            w.groups[i].instances = start..all.len() as u32;
        }
        let start = all.len() as u32;
        if self.piles.is_some() {
            for z in cell.y - RING..=cell.y + RING {
                for x in cell.x - RING..=cell.x + RING {
                    all.extend_from_slice(&w.pile_tiles[&(x, z)]);
                }
            }
        }
        w.piles.instances = start..all.len() as u32;
        assert!(all.len() <= MAX_INSTANCES);
        if !all.is_empty() {
            q.write_buffer(&self.instances, 0, bytemuck::cast_slice(&all));
        }
        if let Some(life) = &self.reef_life {
            life.upload(q, cell, self.kelp.is_some());
        }
        let centre = (cell.as_vec2() + 0.5) * TILE;
        if let Some(kelp) = &self.kelp {
            kelp.enter(cell, &self.sampler);
        }
        let (mut v, ix) = sediment(centre, &self.sampler, &w.bed);
        if self.coastal_habitat {
            let plants = |kind: usize| {
                let r = &w.groups[kind].instances;
                &all[r.start as usize..r.end as usize]
            };
            shade_plant_beds(&mut v, plants(3), field::CROWN_KINDS.into_iter().flat_map(plants));
            if self.materials.is_some() {
                for kind in materials::STONE_KINDS {
                    materials::bed_contact(&mut v, plants(kind), self.rock_extent[kind]);
                    if let Some(life) = &self.reef_life {
                        materials::bed_contact(&mut v, &life.claimed(kind), self.rock_extent[kind]);
                    }
                }
                if let Some(life) = &self.reef_life {
                    let contacts = life.rock_contacts();
                    materials::bed_contact(&mut v, &contacts, Vec3::new(1.0, reef_life::ROCK_TOP, 1.0));
                }
            }
            if let Some(texture) = canopy_map {
                let discs = self.kelp.as_ref().map(|k| k.canopy(centre)).unwrap_or_default();
                let stands = self.leaf_area.iter().zip(field::CROWN_KINDS.map(plants)).map(|(leaves, stands)| (leaves.as_slice(), stands));
                if discs.is_empty() {
                    w.canopy_bands = canopy::write(q, texture, centre, stands, &discs);
                    w.canopy_origin = canopy::origin(centre);
                    w.canopy_job = None;
                } else {
                    // (`--kelp-forest`) a forest's map over this frame and the next two
                    // (its ~2000 discs took ~1 ms in one frame); the old map stays
                    // where it was until then (`update`).
                    w.canopy_job = Some(canopy::Job::new(centre, stands, discs));
                }
            }
        }
        if let Some(piles) = &self.piles {
            // Toward the sun under the water: its slope cut by refraction (1.333).
            let k = look.frame().key_dir;
            let sun = Vec3::new(k[0] as f32, k[1] as f32, k[2] as f32).normalize_or(Vec3::Y);
            let across = Vec2::new(sun.x, sun.z) / 1.333;
            let sun = Vec3::new(across.x, (1. - across.length_squared()).max(0.).sqrt(), across.y);
            piles.shade_bed(&mut v, sun);
        }
        if self.env & ENV_BED_RIPPLES != 0 {
            let (origin, nodes) = ripples::lattice(centre, &self.sampler);
            w.ripple_origin = origin;
            w.ripples = nodes;
        }
        if !ix.is_empty() {
            q.write_buffer(&self.sediment, 0, bytemuck::cast_slice(&v));
            q.write_buffer(&self.sediment_indices, 0, bytemuck::cast_slice(&ix));
        }
        w.bed = v;
        w.sediment_indices = ix.len() as u32;
        w.cell = Some((cell.x, cell.y));
    }
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, look: &look::LookGpu) -> bool {
        let w = self.window.lock().unwrap();
        if !w.visible {
            return false;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        look.bind_main(pass);
        if let Some(m) = &self.materials { pass.set_bind_group(2,&m.group,&[]); }
        if w.sediment_indices > 0 {
            pass.set_vertex_buffer(0, self.sediment.slice(..));
            pass.set_vertex_buffer(1, self.sediment_instance.slice(..));
            pass.set_index_buffer(self.sediment_indices.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..w.sediment_indices, 0, 0..1);
        }
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_vertex_buffer(1, self.instances.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        for (kind, g) in w.groups.iter().enumerate().chain([(usize::MAX, &w.piles)]) {
            // (`--fish-life`) the habitat's fish swim in the fish pipeline instead.
            if self.fish.is_some() && fish::HABITAT_FISH.iter().any(|(k, _)| *k == kind) {
                continue;
            }
            if !g.instances.is_empty() {
                pass.draw_indexed(g.indices.clone(), 0, g.instances.clone());
            }
        }
        if let Some(kelp) = &self.kelp {
            kelp.draw(pass, (&self.vertices, &self.indices));
        }
        if let Some(life) = &self.reef_life {
            life.draw(pass);
        }
        if let Some(f) = &self.fish {
            f.draw(pass, look, &self.vertices, &self.indices);
        }
        true
    }
}
/// The bed receives less diffuse sky beneath a canopy. Accumulate the solid
/// angle of nearby crowns on the metre grid. Alpha zero still denotes dry land.
fn shade_plant_beds<'a>(bed: &mut [Vertex], grass: &'a [Instance], kelp: impl Iterator<Item = &'a Instance>) {
    let Some(first) = bed.first() else {
        return;
    };
    let origin = Vec2::new(first.pos[0], first.pos[2]);
    for v in bed.iter_mut().filter(|v| v.color[3] != 0) {
        v.color[3] = 255;
    }
    for plant in grass.iter().chain(kelp) {
        let centre = Vec2::new(plant.at[0], plant.at[2]) - origin;
        let canopy = plant.traits[0] == 11.;
        let width = if canopy {
            plant.shape[0] * 0.46
        } else {
            plant.shape[0] * 0.83
        };
        let radius = (width + 0.5).max(0.55);
        let low = (centre - radius).floor().as_ivec2().max(glam::IVec2::ZERO);
        let high = (centre + radius)
            .ceil()
            .as_ivec2()
            .min(glam::IVec2::splat(BED_SIDE as i32 - 1));
        for z in low.y..=high.y {
            for x in low.x..=high.x {
                let v = &mut bed[z as usize * BED_SIDE + x as usize];
                if v.color[3] == 0 {
                    continue;
                }
                let d2 =
                    (Vec2::new(x as f32, z as f32) - centre).length_squared() / (radius * radius);
                let covered = (1. - d2).max(0.).powi(2);
                let loss = if canopy { 0.44 } else { 0.19 };
                v.color[3] = ((v.color[3] as f32 * (1. - loss * covered)).round() as u8).max(1);
            }
        }
    }
}

fn sediment(centre: Vec2, sample: &Sampler, previous: &[Vertex]) -> (Vec<Vertex>, Vec<u32>) {
    let mut verts = Vec::with_capacity(BED_SIDE * BED_SIDE);
    let mut wet = Vec::with_capacity(verts.capacity());
    let old_origin = previous.first().map(|v| Vec2::new(v.pos[0], v.pos[2]));
    for z in 0..BED_SIDE {
        for x in 0..BED_SIDE {
            let q = centre + Vec2::new(x as f32 - 21., z as f32 - 21.);
            if let Some(origin) = old_origin {
                let offset = (q - origin).as_ivec2();
                if (0..BED_SIDE as i32).contains(&offset.x)
                    && (0..BED_SIDE as i32).contains(&offset.y)
                {
                    let v = previous[offset.y as usize * BED_SIDE + offset.x as usize];
                    wet.push(v.color[3] != 0);
                    verts.push(v);
                    continue;
                }
            }
            let s = sample(q).filter(|s| s.shore > 0.05 && s.floor < field::SEA - 0.02);
            wet.push(s.is_some());
            let rgb = s.map_or([0; 4], |s| {
                [
                    if s.offshore { 0 } else { 255 },
                    (s.beach * 255.) as u8,
                    (s.pacific * 255.) as u8,
                    255,
                ]
            });
            verts.push(Vertex {
                pos: [q.x, s.map_or(0., |s| s.floor) + 0.012, q.y],
                normal: [0., 1., 0.],
                color: rgb,
                blade: [0.; 4],
            });
        }
    }
    let mut ix = Vec::with_capacity((BED_SIDE - 1).pow(2) * 6);
    for z in 0..BED_SIDE - 1 {
        for x in 0..BED_SIDE - 1 {
            let a = z * BED_SIDE + x;
            for f in [
                [a, a + BED_SIDE, a + 1],
                [a + 1, a + BED_SIDE, a + BED_SIDE + 1],
            ] {
                if f.iter().all(|&i| wet[i]) {
                    ix.extend(f.map(|i| i as u32));
                }
            }
        }
    }
    (verts, ix)
}

// The sediment mesh is 12 mm above the opaque terrain. Blend its radiance
// into that terrain in linear HDR, before underwater extinction. Keep the
// same depth test and writes for occlusion by the bed. The rest of the
// habitat returns unit coverage in this pipeline.
fn sediment_blend(o: &look::LookOptions) -> Option<wgpu::BlendState> {
    (o.wave_optics && o.habitat_env & ENV_NO_SEDIMENT_BLEND == 0).then_some(wgpu::BlendState::ALPHA_BLENDING)
}

/// The habitat shader for these options (`materials`: the reef scans' WGSL, if
/// bound; `kelp`: whether the kelp forest draws).
fn shader_source(materials: Option<&str>, o: &look::LookOptions, piles: bool, kelp: bool) -> String {
    format!(
        "const REEF_MATERIALS: bool = {};\nconst DIVE_DETAIL: bool = {};\nconst COASTAL_HABITAT: bool = {};\nconst REEF_ROCKS: bool = {};\nconst CANOPY_LIGHT: bool = {};\nconst KF_WAVE_OPTICS: bool = {};\nconst SEDIMENT_BLEND: bool = {};\nconst SWELL_DIR: f32 = {:.7};\nconst SWELL_OMEGA: f32 = {:.7};\n{}{}{}{}{}",
        materials.is_some(), o.dive_detail, o.coastal_habitat, o.reef_rocks, o.reef_canopy_light, o.wave_optics && kelp,
        sediment_blend(o).is_some(), eo_water::waves::SWELL_DIR,
        std::f64::consts::TAU / eo_water::waves::SWELL_TP[0], env_constants(o.habitat_env, piles), kelp_forest::constants(kelp),
        crate::wgsl!("ocean_life/habitat.wgsl"), crate::wgsl!("ocean_life/kelp_blade.wgsl"), crate::wgsl!("ocean_life/kelp_forest.wgsl"),
    ) + materials.unwrap_or(
        "fn reef_material(k:u32,p:vec3f,local:vec3f,dx:vec3f,dy:vec3f,s:ReefSurface,b:f32)->ReefSurface{return s;}")
}

/// The opt-in parts' WGSL constants (`habitat.wgsl` reads them).
fn env_constants(env: u32, piles: bool) -> String {
    format!(
        "const KELP_VARIETY: bool = {};\nconst FISH_FLIGHT: bool = {};\nconst BED_RIPPLES: bool = {};\nconst PIER_PILES: bool = {};\n\
         const PILE_KIND: u32 = {}u;\nconst SEA_Y: f32 = {:.4};\nconst MHHW_Y: f32 = {:.4};\nconst MLLW_Y: f32 = {:.4};\n\
         const RIPPLE_SIDE: i32 = {};\nconst ORBITAL_RATIO: f32 = {:.4};\nconst ANORBITAL_D50: f32 = {:.1};\nconst D50_FINE: f32 = {:.6};\nconst D50_COARSE: f32 = {:.6};\n\
         const UNDER_DECK_FLOOR: f32 = {:.3};\n",
        env & ENV_KELP_VARIETY != 0,
        env & ENV_FISH_FLIGHT != 0,
        env & ENV_BED_RIPPLES != 0,
        env & ENV_PIER_PILES != 0 && piles,
        piles::KIND,
        field::SEA,
        field::SEA as f64 + eo_water::beaches::MHHW_ABOVE_MSL_M,
        field::SEA as f64 - eo_water::beaches::MLLW_BELOW_MSL_M,
        ripples::SIDE,
        ripples::ORBITAL_RATIO,
        ripples::ANORBITAL_D50,
        ripples::D50_FINE_M,
        ripples::D50_COARSE_M,
        piles::UNDER_DECK_FLOOR,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    #[test]
    fn the_habitat_shader_validates_with_every_environment_part() {
        let scans = format!("const SCAN_METRES: vec3f=vec3f(2.,3.94,2.);\n{}", crate::wgsl!("ocean_life/materials.wgsl"));
        let main = crate::look::LookOptions::default();
        for env in 0..ENV_KELP_FOREST * 2 {
            for full in [false, true] {
                let o = look::LookOptions {
                    habitat_env: env,
                    dive_detail: full,
                    coastal_habitat: full,
                    reef_rocks: full,
                    reef_canopy_light: full,
                    ..main.clone()
                };
                let src = shader_source(full.then_some(scans.as_str()), &o, env & ENV_PIER_PILES != 0, env & ENV_KELP_FOREST != 0)
                    + &if reef_life_regions(env) != 0 { reef_life::shader() } else { String::new() };
                let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("habitat {env} {full}: {}", e.emit_to_string(&src)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("habitat {env} {full}: {e:?}"));
            }
        }
    }

    #[test]
    fn wave_optics_require_the_kelp_forest_to_draw_blades() {
        for kelp in [false, true] {
            for wave_optics in [false, true] {
                let o = look::LookOptions { wave_optics, ..Default::default() };
                let src = shader_source(None, &o, false, kelp);
                assert_eq!(src.contains("const KF_WAVE_OPTICS: bool = true;"), kelp && wave_optics);
                assert_eq!(src.contains("const SEDIMENT_BLEND: bool = true;"), wave_optics);
                let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap();
            }
        }
    }

    #[test]
    fn the_environment_switches_toggle_their_own_bits() {
        let raw = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(env_from_args(&raw(&["--play"])), 0);
        assert_eq!(env_from_args(&raw(&["--pier-piles", "--bed-ripples"])), ENV_PIER_PILES | ENV_BED_RIPPLES);
        assert_eq!(env_from_args(&raw(&["--fish-flight", "--kelp-variety", "--no-fish-flight"])), ENV_KELP_VARIETY);
        assert!(is_env_switch("--no-kelp-variety") && is_env_switch("--pier-piles") && !is_env_switch("--piles"));
        assert!(is_env_switch("--sediment-blend") && is_env_switch("--no-sediment-blend"));
        for mode in ["--bench", "--shots", "--clip"] {
            for (forms, enabled) in [
                (["--no-sediment-blend", "--sediment-blend"], true),
                (["--sediment-blend", "--no-sediment-blend"], false),
            ] {
                let habitat_env = env_from_args(&raw(&[mode, "--underwater-habitats", "--bed-ripples", forms[0], forms[1]]));
                assert_eq!(habitat_env & ENV_BED_RIPPLES, ENV_BED_RIPPLES);
                for wave_optics in [false, true] {
                    let o = look::LookOptions { wave_optics, habitat_env, ..Default::default() };
                    assert_eq!(sediment_blend(&o).is_some(), enabled && wave_optics);
                }
            }
        }
    }

    #[test]
    fn the_reef_lifes_outcrops_are_solid_only_with_its_switch() {
        let sample: Sampler = Arc::new(|_| Some(field::Site { floor: field::SEA - 9., shore: 60., beach: 0., pacific: 0.9, offshore: false }));
        let mut forms = StoneForms { bounds: [(glam::Vec3::ZERO, glam::Vec3::ZERO); KINDS.len()], reef: true, rock_aprons: true, reef_outcrops: false };
        let count = |f: &StoneForms| (-8..8).flat_map(|x| (-8..8).map(move |z| (x, z))).map(|(x, z)| stones(f, &sample, x, z).len()).sum::<usize>();
        assert_eq!(count(&forms), 0, "no stone kind has bounds here, so only outcrops can be solid");
        forms.reef_outcrops = true;
        assert!(count(&forms) > 0);
    }

    #[test]
    fn scrolling_the_bed_reuses_only_the_overlapping_world_samples() {
        let calls = Arc::new(AtomicUsize::new(0));
        let count = calls.clone();
        let sample: Sampler = Arc::new(move |p| {
            count.fetch_add(1, Ordering::Relaxed);
            Some(field::Site {
                floor: -2.0 - p.y * 0.01,
                shore: p.x + p.y,
                beach: 0.3,
                pacific: 0.8,
                offshore: false,
            })
        });
        let (before, _) = sediment(Vec2::new(-3., 3.), &sample, &[]);
        calls.store(0, Ordering::Relaxed);
        let centre = Vec2::new(-9., 9.);
        let (v, ix) = sediment(centre, &sample, &before);
        assert_eq!(
            calls.load(Ordering::Relaxed),
            BED_SIDE * BED_SIDE - (BED_SIDE - 6).pow(2)
        );
        let (fresh, indices) = sediment(centre, &sample, &[]);
        assert_eq!(ix, indices);
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&v),
            bytemuck::cast_slice::<_, u8>(&fresh)
        );
    }
}
