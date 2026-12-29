//! Worktree previews use the running renderer's bind layouts and draw lists.
//! The worker builds an immutable version. Only a complete version can reach
//! a frame. No borrowed source or per-session scene data enters a global cache.
mod benchmark;
mod model;

use crate::{Renderer, look, shader_src::live_wgsl};
use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Weak};
use wgpu::{BindGroupLayout, RenderPipeline as Pipe, TextureView};

pub use benchmark::{Measurement, Sample, Work};
pub use model::{Inventory, ModelInput};
type Key = [u8; 32];
type Sources = BTreeMap<String, String>;

const POST: u8 = 1;
const SKY: u8 = 2;
const CITY: u8 = 4;
const PROPS: u8 = 8;
const AGENTS: u8 = 16;
const MODEL: u8 = 32;
const LIT: u8 = CITY | PROPS | AGENTS | MODEL;
const ALL: u8 = LIT | SKY | POST;

const MODULES: &[(&str, u8)] = &[
    ("look_post.wgsl", POST),
    ("look_camera.wgsl", POST),
    ("look_finish.wgsl", POST),
    ("photo_camera_response.wgsl", POST),
    ("look_sky.wgsl", SKY),
    ("look_common.wgsl", ALL),
    ("sky_common.wgsl", ALL),
    ("sky_atmo.wgsl", ALL),
    ("look_light.wgsl", LIT),
    ("sky_light_core.wgsl", LIT),
    ("draw.wgsl", CITY | AGENTS | MODEL),
    ("cc0.wgsl", CITY | AGENTS | MODEL),
    ("props_draw.wgsl", PROPS),
    ("props_yards.wgsl", PROPS),
    ("agents_draw.wgsl", AGENTS),
    ("agents_common.wgsl", AGENTS),
    ("agents_dents.wgsl", AGENTS), // (`--car-damage`) agents_dents.rs
    // (CM2) the car records: their look constants (eo-render car_records.rs)
    (crate::car_records::MODULE, AGENTS),
    // (CM8, `--car-wear`) the fleet bodies' baked masks, appended with the switch alone
    ("car_wear.wgsl", AGENTS),
    // (CM5) the glass records (eo-agents `automotive::glass`, `records::SHADER_SETS`)
    ("car-glass.json", AGENTS),
    // (CM6) the lamp records: their constants in `--car-lamp-master`'s blocks (records::SHADER_SETS)
    ("car-lamps.json", AGENTS),
    // (CM7) the wheels' and the floating calipers' records (`--car-wheel-master`)
    ("car-wheels.json", AGENTS),
    ("car-calipers.json", AGENTS),
    // (CM9, `--car-decals`) the stickers' records (records::SHADER_SETS) and their code
    ("car-decals.json", AGENTS),
    ("car_decals.wgsl", AGENTS),
    // (CM3, `--car-wear`) the age and dirt records (records::SHADER_SETS) and their code
    ("car-age.json", AGENTS),
    ("car_age.wgsl", AGENTS),
    // (CM4) the layered paint's records (eo-agents car-paint.json, `records::SHADER_SETS`)
    ("car-paint.json", AGENTS),
    ("agents_car_paint.wgsl", AGENTS),
    ("rooms.wgsl", CITY),
    ("window_openings.wgsl", CITY),
    ("window_joinery.wgsl", CITY),
    ("weathering.wgsl", CITY),
    ("facade_age.wgsl", CITY),
    ("park_materials.wgsl", CITY),
    ("window_optics.wgsl", CITY),
    ("pane_weather.wgsl", CITY),
    ("porch_light.wgsl", CITY),
    ("far_box.wgsl", CITY),
    ("fitted_finish.wgsl", CITY),
    ("preview_model.wgsl", MODEL),
];

pub fn modules() -> Vec<&'static str> {
    MODULES.iter().map(|m| m.0).collect()
}

fn model_source() -> std::borrow::Cow<'static, str> {
    crate::shader_src::current("preview_model.wgsl", crate::wgsl!("preview_model.wgsl"))
}

fn dependency(name: &str) -> Result<u8> {
    MODULES
        .iter()
        .find(|m| m.0 == name)
        .map(|m| m.1)
        .with_context(|| format!("unsupported live shader {name}, see earth_features"))
}

pub struct Compiler {
    device: wgpu::Device,
    features: look::ShaderFeatures,
    format: wgpu::TextureFormat,
    samples: u32,
    post: BindGroupLayout,
    sky: BindGroupLayout,
    city: [BindGroupLayout; 2],
    classes: Vec<(Pipe, Option<u32>, bool)>,
    glass: bool,
    agents: Option<([BindGroupLayout; 3], bool, bool, bool)>, // (layouts, people, cars only, `--car-damage` dents)
    props: Option<([BindGroupLayout; 3], String)>,
    material: BindGroupLayout,
    programs: HashMap<Key, Weak<Programs>>,
    assets: model::Assets,
    /// (`EO_LIVE_GAME=1`) the play frame's own class recipe.
    game: Option<crate::live_game::GameCompiler>,
}

#[derive(Default)]
struct Programs {
    city: Vec<(Pipe, Pipe)>,
    sky: Option<Pipe>,
    post: Option<Pipe>,
    agents: Option<[Pipe; 2]>,
    props: Option<[Pipe; 4]>,
    model: Option<[Pipe; 2]>,
}

#[derive(Default)]
pub struct Version {
    // Each entry holds one pass family. Unrelated saves keep their pipelines.
    programs: Vec<Arc<Programs>>,
    models: Vec<model::Model>,
    pub triangles: u64,
    pub rebuilt: Vec<&'static str>,
    /// (`"target":"game"`) the real play frame's replacement pipelines.
    pub game: Option<Arc<crate::live_game::GamePipes>>,
}

impl Compiler {
    pub fn new(r: &Renderer) -> Result<Self> {
        ensure!(
            !r.debug_ids,
            "debug ID output cannot host live worktree previews"
        );
        let mut classes = vec![];
        let mut glass = false;
        if let Some(c) = r.class_pipelines.as_ref() {
            glass = c.glass.is_some();
            let mut class = |p: &Pipe, kind, free| classes.push((p.clone(), Some(kind), free));
            class(&c.general, look::CITY_GENERAL, c.general_near.is_some());
            class(&c.street, look::CITY_STREET, c.street_near.is_some());
            class(&c.landmark, look::CITY_LANDMARK, false);
            if let Some(p) = &c.special {
                class(p, look::CITY_SPECIAL, false);
            }
            if let Some(p) = &c.glass {
                class(p, look::CITY_GLASS, false);
            }
            if let Some(p) = &c.general_near {
                class(p, look::CITY_GENERAL, false);
            }
            if let Some(p) = &c.street_near {
                class(p, look::CITY_STREET, false);
            }
        } else {
            classes.push((
                r.opaque_pipeline
                    .as_ref()
                    .context("no city pipeline")?
                    .clone(),
                None,
                false,
            ));
        }
        classes.push((r.blend_pipeline.clone(), None, false));
        let device = r.gpu_device().clone();
        Ok(Self {
            features: look::shader_features(),
            format: r.color_format,
            samples: r.sample_count,
            post: r.look.post_pipeline.get_bind_group_layout(0),
            sky: r.look.sky_pipeline.get_bind_group_layout(0),
            city: [r.draw_bgl.clone(), r.look.main_bind_group_layout().clone()],
            classes,
            glass,
            agents: r.agents.get().map(|a| {
                (
                    a.preview_layouts(),
                    a.preview_variant.0,
                    a.preview_variant.1,
                    a.dents_on(),
                )
            }),
            props: r
                .props
                .get()
                .map(|p| (p.preview_layouts(), p.prop_types.clone())),
            material: model::layout(&device),
            device,
            programs: HashMap::new(),
            assets: model::Assets::new(r.queue.clone()),
            game: r.live_game_compiler(),
        })
    }

    /// Whether this game can take `"target":"game"` (`EO_LIVE_GAME=1`).
    pub fn game_target(&self) -> bool {
        self.game.is_some()
    }

    pub fn build(&mut self, files: Sources, inputs: &[ModelInput]) -> Result<Version> {
        self.build_for(files, inputs, false)
    }

    /// `game`: also compile the real play frame's pipelines (the city's classes
    /// with their traced G-buffer twins by the start-up recipe; the sky and post,
    /// whose preview pipelines share the frame's descriptors).
    pub fn build_for(&mut self, files: Sources, inputs: &[ModelInput], game: bool) -> Result<Version> {
        ensure!(!game || self.game.is_some(), "start the game with EO_LIVE_GAME=1 for target game");
        let game_city = game && files.keys().any(|n| dependency(n).is_ok_and(|f| f & CITY != 0));
        let game_files = files.clone();
        let mut mask = if inputs.is_empty() { 0 } else { MODEL };
        let mut fingerprints = vec![];
        for (name, src) in &files {
            let family = dependency(name)?;
            ensure!(
                family != MODEL || !inputs.is_empty(),
                "model shader needs a preview model"
            );
            mask |= family;
            ensure!(!src.trim().is_empty(), "{name} is empty");
            fingerprints.push((family, name.clone(), Sha256::digest(src.as_bytes())));
            ensure!(
                family != AGENTS || self.agents.is_some(),
                "no agent library in this game"
            );
            ensure!(
                family != PROPS || self.props.is_some(),
                "no prop library in this game"
            );
        }
        if inputs.is_empty() {
            mask &= !MODEL;
        }
        ensure!(mask != 0, "select a shader, model or texture");
        self.programs.retain(|_, p| p.strong_count() > 0);
        self.assets.prune();
        let mut rebuilt = vec![];
        if self.agents.is_none() {
            mask &= !AGENTS;
        }
        if self.props.is_none() {
            mask &= !PROPS;
        }
        let mut programs = Vec::new();
        look::with_shader_features(self.features, || -> Result<()> {
            for pass in [POST, SKY, MODEL, AGENTS, PROPS, CITY] {
                if mask & pass == 0 {
                    continue;
                }
                let mut digest = Sha256::new();
                digest.update([pass]);
                for (family, name, hash) in &fingerprints {
                    if family & pass != 0 {
                        digest.update(name.as_bytes());
                        digest.update(hash);
                    }
                }
                let key: Key = digest.finalize().into();
                if let Some(previous) = self.programs.get(&key).and_then(Weak::upgrade) {
                    programs.push(previous);
                } else {
                    // A generated source can include unused city helpers. Never
                    // let an unrelated override enter a cached pipeline.
                    let overrides = fingerprints
                        .iter()
                        .filter(|(family, _, _)| family & pass != 0)
                        .map(|(_, name, _)| (name.clone(), files[name].clone()))
                        .collect();
                    let p = Arc::new(crate::shader_src::scoped(overrides, || {
                        self.compile(pass, &mut rebuilt)
                    })?);
                    self.programs.insert(key, Arc::downgrade(&p));
                    programs.push(p);
                }
            }
            Ok(())
        })?;
        let models = checked(&self.device, "model upload", || {
            inputs
                .iter()
                .map(|i| {
                    self.assets
                        .upload(&self.device, &self.material, i, &mut rebuilt)
                })
                .collect::<Result<Vec<_>>>()
        })?;
        let triangles = models.iter().map(|m| m.triangles()).sum();
        let game = if game {
            let mut pipes = crate::live_game::GamePipes::default();
            if game_city {
                let g = self.game.as_ref().unwrap();
                let overrides = game_files
                    .into_iter()
                    .filter(|(n, _)| dependency(n).is_ok_and(|f| f & CITY != 0))
                    .collect();
                let t0 = std::time::Instant::now();
                let city = checked(&self.device, "game city", || {
                    Ok(crate::shader_src::scoped(overrides, || g.city(&self.device)))
                })?;
                ensure!(city.is_some(), "this game draws the city without classes");
                pipes.city = city;
                pipes.rebuilt.push("game city");
                eprintln!("live-game: city classes compiled in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
            }
            pipes.sky = programs.iter().find_map(|p| p.sky.clone());
            pipes.post = programs.iter().find_map(|p| p.post.clone());
            if pipes.sky.is_some() {
                pipes.rebuilt.push("game sky");
            }
            if pipes.post.is_some() {
                pipes.rebuilt.push("game post");
            }
            rebuilt.extend(pipes.rebuilt.iter().copied());
            Some(Arc::new(pipes))
        } else {
            None
        };
        Ok(Version {
            programs,
            models,
            triangles,
            rebuilt,
            game,
        })
    }

    fn compile(&self, mask: u8, rebuilt: &mut Vec<&'static str>) -> Result<Programs> {
        let mut out = Programs::default();
        if mask & POST != 0 {
            let src = fixed_layout(|| {
                [
                    look::look_common_source(),
                    crate::temporal_stability::sharpen_shader().to_owned(),
                    crate::agx::shader().to_owned(),
                    live_wgsl!("photo_camera_response.wgsl").to_owned(),
                    crate::wgsl!("display_output.wgsl").to_owned(),
                    live_wgsl!("look_finish.wgsl").to_owned(),
                    look::camera_wgsl(),
                    live_wgsl!("look_post.wgsl").to_owned(),
                ]
                .join("\n")
            })?;
            out.post = Some(self.pipeline(
                "post",
                &src,
                &[&self.post],
                "post_vs",
                "post_fs",
                &[],
                false,
            )?);
            rebuilt.push("post");
        }
        if mask & SKY != 0 {
            out.sky = Some(self.pipeline(
                "sky",
                &fixed_layout(look::sky_dome_source)?,
                &[&self.sky],
                "sky_vs",
                "sky_fs",
                &[],
                false,
            )?);
            rebuilt.push("sky");
        }
        if mask & MODEL != 0 {
            out.model = Some(model::pipelines(self)?);
            rebuilt.push("model shader");
        }
        if mask & AGENTS != 0 {
            let (layouts, people, cars, dents) = self
                .agents
                .as_ref()
                .context("agent library still loading or unavailable")?;
            let src = fixed_layout(|| crate::agents_dents::splice_if(crate::agents::compact_agent_source(*people, *cars), *dents))?;
            let buffer = wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<eo_agents::AgentVertex>() as u64,
                attributes: &crate::agents::AgentPipes::ATTRS,
                step_mode: wgpu::VertexStepMode::Vertex,
            };
            let make = |glass| {
                self.pipeline(
                    "agents",
                    &src,
                    &layouts.each_ref(),
                    "agent_vs",
                    "agent_fs",
                    std::slice::from_ref(&buffer),
                    glass,
                )
            };
            out.agents = Some([make(false)?, make(true)?]);
            rebuilt.push("agents");
        }
        if mask & PROPS != 0 {
            let (layouts, types) = self
                .props
                .as_ref()
                .context("prop library still loading or unavailable")?;
            let attrs = wgpu::vertex_attr_array![0=>Float32x3,1=>Snorm8x4,2=>Unorm16x2,3=>Unorm8x4,4=>Uint32,5=>Float32];
            let buffers = [wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<crate::props_lib::PropVertex>() as u64,
                attributes: &attrs,
                step_mode: wgpu::VertexStepMode::Vertex,
            }];
            let opaque = fixed_layout(|| crate::props::prop_draw_source_split(types, true))?;
            let cut = fixed_layout(|| crate::props::prop_draw_source_split(types, false))?;
            let make = |src: &str, fs: &str| {
                self.pipeline(
                    "props",
                    src,
                    &layouts.each_ref(),
                    "prop_vs",
                    fs,
                    &buffers,
                    false,
                )
            };
            out.props = Some([
                make(&opaque, "prop_fs")?,
                make(&cut, "prop_fs_cut")?,
                make(&opaque, "prop_fs_fade")?,
                make(&cut, "prop_fs_cut_fade")?,
            ]);
            rebuilt.push("props");
        }
        if mask & CITY != 0 {
            let attrs = wgpu::vertex_attr_array![0=>Float32x3,1=>Snorm8x4,2=>Unorm8x4];
            let buffers = [wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<crate::scene::Vertex>() as u64,
                attributes: &attrs,
                step_mode: wgpu::VertexStepMode::Vertex,
            }];
            for (i, (old, kind, free)) in self.classes.iter().enumerate() {
                let blend = i + 1 == self.classes.len();
                let src = fixed_layout(|| {
                    let src = match kind {
                        Some(id) => look::city_shader_source_class_split(*id, self.glass),
                        None if blend => look::city_shader_source_blend(),
                        None => look::city_shader_source(),
                    };
                    if *free { look::volume_free(src) } else { src }
                })?;
                let new = self.pipeline(
                    "city",
                    &src,
                    &self.city.each_ref(),
                    "vs",
                    "fs",
                    &buffers,
                    blend,
                )?;
                out.city.push((old.clone(), new));
            }
            rebuilt.push("city");
        }
        Ok(out)
    }

    fn pipeline(
        &self,
        label: &str,
        src: &str,
        groups: &[&BindGroupLayout],
        vs: &str,
        fs: &str,
        buffers: &[wgpu::VertexBufferLayout<'_>],
        blend: bool,
    ) -> Result<Pipe> {
        let d = &self.device;
        let post = label == "post";
        let sky = label == "sky";
        checked(d, label, || {
            let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let groups: Vec<_> = groups.iter().copied().map(Some).collect();
            let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &groups,
                immediate_size: 0,
            });
            Ok(d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(vs),
                    buffers: &buffers.iter().cloned().map(Some).collect::<Vec<_>>(),
                    compilation_options: Default::default(),
                },
                primitive: Default::default(),
                depth_stencil: (!post).then(|| wgpu::DepthStencilState {
                    format: crate::DEPTH_FORMAT,
                    depth_write_enabled: Some(!blend && !sky),
                    depth_compare: Some(if blend || sky {
                        wgpu::CompareFunction::GreaterEqual
                    } else {
                        wgpu::CompareFunction::Greater
                    }),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: if post { 1 } else { self.samples },
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: if post { self.format } else { look::HDR_FORMAT },
                        blend: blend.then_some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            }))
        })
    }
}

// Some game layouts use late buffer-size validation. Catch a larger uniform
// here, before it can invalidate the player's command encoder at draw time.
fn fixed_layout(generate: impl Fn() -> String) -> Result<String> {
    let candidate = generate();
    let host = crate::shader_src::scoped(Default::default(), &generate);
    if candidate == host {
        return Ok(candidate);
    }
    let buffers = |text: &str| -> Result<BTreeMap<_, _>> {
        use wgpu::naga::{AddressSpace, front::wgsl};
        let module =
            wgsl::parse_str(text).map_err(|e| anyhow::anyhow!("{}", e.emit_to_string(text)))?;
        let mut bindings = BTreeMap::new();
        for (_, g) in module.global_variables.iter() {
            if let Some(b) = &g.binding
                && matches!(
                    g.space,
                    AddressSpace::Uniform | AddressSpace::Storage { .. }
                )
            {
                let size = module.types[g.ty].inner.size(module.to_ctx());
                bindings.insert((b.group, b.binding), (g.space, size));
            }
        }
        Ok(bindings)
    };
    let expected = buffers(&host)?;
    for ((group, binding), layout) in buffers(&candidate)? {
        ensure!(
            expected.get(&(group, binding)) == Some(&layout),
            "buffer layout changed at group {group} binding {binding}, rebuild the host for GPU interface changes"
        );
    }
    Ok(candidate)
}

#[test]
fn preview_refuses_late_buffer_size_changes_and_restores_sources() {
    let name = "preview_model.wgsl";
    let original = model_source();
    let changed = original.replacen(
        "struct PreviewInstance {",
        "struct PreviewInstance { extra: vec4f,",
        1,
    );
    let shader = || {
        model_source()
            .split("struct PreviewVertex")
            .next()
            .unwrap()
            .to_owned()
    };
    let result =
        crate::shader_src::scoped([(name.to_owned(), changed)].into(), || fixed_layout(shader));
    assert!(result.unwrap_err().to_string().contains("layout changed"));
    assert_eq!(model_source(), original);
}

fn checked<T>(device: &wgpu::Device, label: &str, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let value = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    let errors = [
        pollster::block_on(validation.pop()),
        pollster::block_on(internal.pop()),
        pollster::block_on(oom.pop()),
    ];
    if let Some(e) = errors.into_iter().flatten().next() {
        bail!(
            "preview {label}: {}",
            e.to_string().chars().take(1400).collect::<String>()
        );
    }
    value.map_err(|_| anyhow::anyhow!("preview {label} failed while processing input"))?
}

/// One reusable scratch target shared by every session. It never receives the
/// player's history, and never replaces the depth buffer used for culling.
#[derive(Default)]
pub struct Scratch {
    targets: std::sync::Mutex<Option<Targets>>,
    completed: std::sync::Mutex<Vec<benchmark::Resolve>>,
}

pub(crate) struct Targets {
    pub color: TextureView,
    pub depth: TextureView,
    pub resolve: Option<TextureView>,
}

impl Scratch {
    /// Encode readback only after the measured submission retired. Metal
    /// can return zero fragment-end counters when resolved in the same one.
    pub fn resolve_completed(&self, enc: &mut wgpu::CommandEncoder) {
        let ready = std::mem::take(&mut *self.completed.lock().unwrap());
        for resolve in ready {
            resolve(enc);
        }
    }

    fn target(&self, r: &Renderer, size: (u32, u32)) -> std::sync::MutexGuard<'_, Option<Targets>> {
        let mut cache = self.targets.lock().unwrap();
        if cache
            .as_ref()
            .is_none_or(|t| (t.color.texture().width(), t.color.texture().height()) != size)
        {
            let view = |format, samples| {
                r.gpu_device()
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some("worktree scene"),
                        size: wgpu::Extent3d {
                            width: size.0,
                            height: size.1,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: samples,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    })
                    .create_view(&Default::default())
            };
            *cache = Some(Targets {
                color: view(look::HDR_FORMAT, r.sample_count),
                depth: view(crate::DEPTH_FORMAT, r.sample_count),
                resolve: (r.sample_count > 1).then(|| view(look::HDR_FORMAT, 1)),
            });
        }
        cache
    }
}

pub struct Output {
    pub version: Arc<Version>,
    pub view: TextureView,
    pub scratch: Arc<Scratch>,
    pub measurement: Option<Measurement>,
}

impl Output {
    pub(crate) fn encode(
        &self,
        r: &Renderer,
        enc: &mut wgpu::CommandEncoder,
        source: &TextureView,
        size: (u32, u32),
        draw: impl Fn(
            &mut wgpu::CommandEncoder,
            &Targets,
            &Version,
            Option<(&wgpu::QuerySet, u32)>,
        ) -> bool,
    ) {
        if let Some(m) = &self.measurement {
            if m.is_shader() {
                m.encode(self, r, enc, size, Some((source, &draw)));
            }
            return;
        }
        let v = &self.version;
        let post = v
            .programs
            .iter()
            .find_map(|p| p.post.as_ref())
            .unwrap_or(&r.look.post_pipeline);
        if v.programs.iter().all(|p| p.post.is_some()) {
            r.look.preview_post(enc, source, &self.view, post, None);
            return;
        }
        let cache = self.scratch.target(r, size);
        let t = cache.as_ref().unwrap();
        draw(enc, t, v, None);
        r.look.preview_post(
            enc,
            t.resolve.as_ref().unwrap_or(&t.color),
            &self.view,
            post,
            None,
        );
    }
}

impl Version {
    pub(crate) fn city<'a>(&'a self, original: &'a Pipe) -> &'a Pipe {
        self.programs
            .iter()
            .flat_map(|p| &p.city)
            .find_map(|(a, b)| (a == original).then_some(b))
            .unwrap_or(original)
    }
    pub(crate) fn agents(&self) -> Option<&[Pipe; 2]> {
        self.programs.iter().find_map(|p| p.agents.as_ref())
    }
    pub(crate) fn props(&self) -> Option<&[Pipe; 4]> {
        self.programs.iter().find_map(|p| p.props.as_ref())
    }
    pub(crate) fn sky(&self) -> Option<&Pipe> {
        self.programs.iter().find_map(|p| p.sky.as_ref())
    }
    pub(crate) fn draw_models(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        bg: &wgpu::BindGroup,
        look: &look::LookGpu,
    ) {
        let Some(pipelines) = self.programs.iter().find_map(|p| p.model.as_ref()) else {
            return;
        };
        pass.set_bind_group(0, bg, &[]);
        look.bind_main(pass);
        for (i, pipe) in pipelines.iter().enumerate() {
            pass.set_pipeline(pipe);
            for model in &self.models {
                model.draw(pass, i == 1);
            }
        }
    }
}
