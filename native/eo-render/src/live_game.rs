//! (`EO_LIVE_GAME=1`, with `EO_LIVE=edit`) shader reload into the real play frame.
//!
//! The renderer keeps the recipe it built the city's class pipelines with
//! (layout, targets, class features, materials, the traced G-buffer). A
//! watched source rebuilds those same pipelines with the same code path the
//! start-up build uses, so the swapped frame keeps ray tracing, water, the
//! temporal history and every pass. A version is installed only complete and
//! only between frames; a failed compile leaves the last good one drawing.
//! Off (the default) nothing is kept and the frame reads nothing.
use crate::{ClassPipelines, look, perf_log, rt_composite};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use wgpu::{PipelineLayout, RenderPipeline, ShaderModule};

static ENABLED: AtomicBool = AtomicBool::new(false);
static FROM_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Turn on for this process (tests; eo-app reads `EO_LIVE_GAME`).
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

/// On with `EO_LIVE=edit EO_LIVE_GAME=1` (the live session's own carriers),
/// off by default and with `EO_LIVE_GAME=0`.
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
        || *FROM_ENV.get_or_init(|| {
            std::env::var("EO_LIVE").as_deref() == Ok("edit") && std::env::var("EO_LIVE_GAME").as_deref() == Ok("1")
        })
}

/// Everything the start-up build reads to make one city class pipeline.
#[derive(Clone)]
pub(crate) struct CityRecipe {
    pub layout: PipelineLayout,
    pub visibility_layout: Option<PipelineLayout>,
    pub sample_count: u32,
    pub debug_ids: bool,
    pub rt_targets: Vec<wgpu::TextureFormat>,
    /// (`--vt-visible-feedback`) The last of `rt_targets` takes page requests. `Some(false)`:
    /// the pass has that target, and these shaders count pages as before and leave it alone.
    pub requests: Option<bool>,
    /// (`--city-depth-first`) where the G-buffer pipelines' depth twins go
    pub solid: Option<crate::city_solid::Pairs>,
    pub features: look::ShaderFeatures,
    pub street_gltf: bool,
    pub glass_active: bool,
    pub special_active: bool,
    pub volume_classes: bool,
    pub rt_live: bool,
    pub rt_gi: bool,
    pub rt_refl_on: bool,
    pub rt_shad_on: bool,
    pub strip_frag_ssr_rt: bool,
    /// (`--glass-early-tests`) The glass pipelines built both ways, for the lab's toggle.
    pub glass_pairs: crate::early_tests::GlassPairs,
}

pub(crate) const ATTRS: [wgpu::VertexAttribute; 3] = [
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x3, offset: 0, shader_location: 0 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Snorm8x4, offset: 12, shader_location: 1 },
    wgpu::VertexAttribute { format: wgpu::VertexFormat::Unorm8x4, offset: 16, shader_location: 2 },
];

// Match all routes to the street list in cull.wgsl::city_class.
// Streamed models can select any tagged material. Paint and structure
// decks also route by object kind, even with an untagged material.
pub(crate) fn street_uses_gltf(objects: &[crate::GpuObject], materials: &[crate::GpuMaterial]) -> bool {
    use crate::scene::ObjectKind;
    materials.iter().any(|m| m.flags & crate::authored::F_STREET != 0 && m.emissive[3] < 0.0)
        || objects.iter().any(|o| {
            let kind = o.object_kind();
            (kind == ObjectKind::StreetPaint as u32 || kind == ObjectKind::StructureDeck as u32)
                && materials.get(o.material as usize).is_none_or(|m| m.emissive[3] < 0.0)
        })
}

#[test]
fn mapped_model_street_routing_preserves_extension_records() {
    use crate::scene::ObjectKind;
    let mut m = crate::GpuMaterial::vertex_colour();
    m.emissive[3] = -2.;
    let object = |kind| crate::GpuObject::new(kind, [0.; 3], [1.; 3], 0, 12, 0);
    assert!(!street_uses_gltf(&[object(ObjectKind::Model)], &[m]));
    for kind in [ObjectKind::StreetPaint, ObjectKind::StructureDeck] {
        assert!(street_uses_gltf(&[object(kind)], &[m]));
        assert!(street_uses_gltf(&[object(kind)], &[]));
    }
    m.flags |= crate::authored::F_STREET;
    assert!(street_uses_gltf(&[], &[m]));
    m.emissive[3] = 0.;
    assert!(!street_uses_gltf(&[object(ObjectKind::Street)], &[m]));
}

// Masked UV0 models and park landmarks are retagged before culling,
// after their original records qualify for Nanite visibility. Keep the
// same face identity when their final camera class is SPECIAL.
pub(crate) fn owns_camera_faces(class: u32, park_aaa: bool) -> bool {
    matches!(class, look::CITY_GENERAL | look::CITY_LANDMARK)
        || (park_aaa && class == look::CITY_SPECIAL)
}

#[test]
fn nanite_cutout_special_reads_winners_in_forward_and_traced_camera() {
    use crate::{authored::{F_ALPHA_MASK, F_UV0_MAPS}, cluster_draw::raster::ownership};
    use wgpu::naga::{self, valid::GlobalUse};

    assert!(!owns_camera_faces(look::CITY_SPECIAL, false));
    for class in [look::CITY_GLASS, look::CITY_STREET] {
        assert!(!owns_camera_faces(class, true));
    }
    for class in [look::CITY_GENERAL, look::CITY_LANDMARK] {
        assert!(owns_camera_faces(class, false) && owns_camera_faces(class, true));
    }
    let mut leaf = crate::GpuMaterial::vertex_colour();
    leaf.flags = F_ALPHA_MASK | F_UV0_MAPS;
    leaf.layer = 0;
    leaf.base[3] = 0.5;
    for house in [false, true] {
        // Cutout-only scenes reuse the combined model material. With a
        // house present the dedicated SPECIAL material takes the same face.
        let features = look::ShaderFeatures {
            park_aaa: true, house, structures: false, tunnels: false, seabed: false,
            station: false, rt_gi: true, rt_reflect: true, rt_shadows: false,
            ..look::ShaderFeatures::ALL
        };
        let class = look::CITY_SPECIAL;
        assert!(owns_camera_faces(class, features.park_aaa));
        let src = look::with_shader_features(features, || {
            let city = look::city_material_source(&[leaf], class, false);
            let src = rt_composite::ensure_rt_gbuf_wgsl(city, true, true, false);
            ownership::class_source(src, class)
        });
        let module = naga::front::wgsl::parse_str(&src)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all(),
        ).validate(&module).unwrap();
        // The mask-only fallback uses combined shader text. The actual
        // list never contains kit paint and needs no feedback binding.
        assert!(!module.global_variables.iter().any(|(_, v)|
            v.binding.is_some_and(|b| b.group == 2 && b.binding == 2)));
        for name in ["fs", "fs_rtg"] {
            let entry = module.entry_points.iter().position(|e| e.name == name).unwrap();
            let uses = info.get_entry_point(entry);
            for binding in [0, 1] {
                let (var, _) = module.global_variables.iter().find(|(_, v)| {
                    v.binding.is_some_and(|b| b.group == 2 && b.binding == binding)
                }).unwrap();
                assert!(uses[var].contains(GlobalUse::READ),
                    "{name} lost winner input {binding}, house={house}");
            }
            for (var, data) in module.global_variables.iter() {
                if data.binding.is_some_and(|b| b.group == 2) {
                    assert!(!uses[var].intersects(GlobalUse::WRITE | GlobalUse::ATOMIC));
                }
            }
        }
    }
}

/// On Apple, a failed worker is still in the outer startup queue unless
/// the pipeline was built in a checked scope. Only the final interruption
/// of this one pipeline can use its existing combined counterpart.
const SPECIAL_WRITER: &str = "vt-feedback-draw-opaque-rt-special";

fn special_writer<T>(result: anyhow::Result<T>) -> anyhow::Result<Option<T>> {
    match result {
        Ok(writer) => Ok(Some(writer)),
        Err(error) => {
            let message = error.to_string();
            let prefix = format!("pipeline initialization failed: {SPECIAL_WRITER:?}: Linkage failed for stage ");
            if message.starts_with(&prefix)
                && message.contains("new_render_pipeline_state:")
                && message.contains("XPC_ERROR_CONNECTION_INTERRUPTED")
                && !message.contains('\n')
            {
                eprintln!("VT: Metal interrupted the SPECIAL writer after retries. Using combined SPECIAL shading and feedback. {message}");
                Ok(None)
            } else {
                Err(error)
            }
        }
    }
}

#[test]
fn vt_special_writer_only_recovers_an_isolated_metal_interruption() {
    assert_eq!(special_writer(Ok(7)).unwrap(), Some(7));
    let gone = "pipeline initialization failed: \"vt-feedback-draw-opaque-rt-special\": Linkage failed for stage ShaderStages(VERTEX | FRAGMENT): new_render_pipeline_state: NSError { code: 2, localizedDescription: \"Compilation failed due to an interrupted connection: XPC_ERROR_CONNECTION_INTERRUPTED. This error occurred after multiple retries.\" }";
    let failure = |s: &str| special_writer::<u32>(Err(anyhow::anyhow!("{}", s)));
    assert!(failure(gone).unwrap().is_none());
    assert!(failure(&gone.replace(SPECIAL_WRITER, "vt-feedback-draw-opaque-rt-general")).is_err());
    assert!(failure(&gone.replace("new_render_pipeline_state:", "MSL:")).is_err());
    for error in ["validation error", "new_render_pipeline_state: invalid binding",
                  "compiler reports XPC_ERROR_CONNECTION_INTERRUPTED", "out of memory"] {
        assert!(failure(error).is_err());
        assert!(failure(&format!("{gone}\n{error}")).is_err());
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Variant { Original, NoWrite, Feedback, BatchedFeedback }

impl Variant {
    fn fragment_source(self, src: String, class: u32, owned: bool, visible: bool) -> String {
        use crate::cluster_draw::raster::ownership;
        use crate::virtual_texture::specialization;
        // Both opaque lists shade Nanite winners. Masked faces and VT
        // replays keep the ownership guard without material return credit.
        let src = if !owned {
            src
        } else if self == Self::Original && !visible && matches!(class, look::CITY_GENERAL | look::CITY_LANDMARK) {
            ownership::camera_source(src)
        } else {
            ownership::class_source(src, class)
        };
        match self {
            Self::Original => src,
            Self::NoWrite => specialization::no_feedback(src),
            Self::Feedback => specialization::feedback_only(src),
            Self::BatchedFeedback => specialization::batch::writer(src),
        }
    }
}

#[cfg(test)]
mod landmark_shade;

impl CityRecipe {
    /// The same city with its page counts made in the shaders (`requests`).
    pub(crate) fn counting(&self) -> Self {
        Self { requests: self.requests.map(|_| false), solid: None, ..self.clone() }
    }

    /// (`--glass-rt`) The traced glass's shader; `strip`: without the park's bindings.
    pub(crate) fn blend_rt_source(features: look::ShaderFeatures, strip: bool) -> String {
        let raw = look::with_shader_features(features, || look::city_shader_source_blend_rt(&crate::rt_scene::city_blend_trace_wgsl(2)));
        if strip { crate::strip_park_bindings_for_blend_rt(raw) } else { raw }
    }

    pub(crate) fn blend_rt_source_on(d: &wgpu::Device, features: look::ShaderFeatures, strip: bool) -> String {
        let mode = crate::sky::glass_history::Mode::select(d.features(), features);
        let source = mode.writer(Self::blend_rt_source(features, strip));
        if crate::rt_scene::lumen_evidence::enabled() {
            crate::rt_scene::lumen_evidence::front::instrument(source, d.features(), features)
        } else {
            source
        }
    }

    /// The glass's pipelines, (`--glass-rt`) the traced one first over `rt` (its layout, and
    /// whether the park's bindings are stripped from its source), then the plain blend.
    pub(crate) fn blend(&self, d: &wgpu::Device, features: look::ShaderFeatures, rt: Option<(&PipelineLayout, bool)>) -> (Option<RenderPipeline>, RenderPipeline) {
        let rt = rt.map(|(layout, strip)| {
            let t0 = std::time::Instant::now();
            let src = Self::blend_rt_source_on(d, features, strip);
            // (`--glass-early-tests`) the marked module: a hidden pane does not run
            let pipe = self.glass_pairs.build(|marked| {
                let module = crate::pipeline_threads::module(&d, Some(&crate::early_tests::label("draw-blend-rt", marked)), &src);
                self.pipeline(d, layout, &module, "draw-blend-rt", true, false)
            });
            perf_log::log_shader("draw-blend-rt", &src, t0.elapsed().as_secs_f64() * 1e3);
            pipe
        });
        let t0 = std::time::Instant::now();
        let src = look::with_shader_features(features, look::city_shader_source_blend);
        let pipe = self.glass_pairs.build(|marked| {
            let module = crate::pipeline_threads::module(&d, Some(&crate::early_tests::label("draw-blend", marked)), &src);
            self.pipeline(d, &self.layout, &module, "draw-blend", true, false)
        });
        perf_log::log_shader("draw-blend", &src, t0.elapsed().as_secs_f64() * 1e3);
        (rt, pipe)
    }

    /// One city pipeline (the start-up build's `make_with_layout`).
    pub fn pipeline(&self, d: &wgpu::Device, layout: &PipelineLayout, module: &ShaderModule, label: &str, blend: bool, rt: bool) -> RenderPipeline {
        self.pipeline_for(d, layout, module, label, blend, rt, false, false)
    }

    fn pipeline_for(&self, d: &wgpu::Device, layout: &PipelineLayout, module: &ShaderModule, label: &str, blend: bool, rt: bool, feedback: bool, face_keys: bool) -> RenderPipeline {
        let color = wgpu::ColorTargetState {
            format: look::HDR_FORMAT, // the city renders HDR; post writes the output format
            blend: blend.then_some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        };
        let ids = wgpu::ColorTargetState {
            format: crate::IDS_FORMAT,
            blend: None,
            write_mask: if blend { wgpu::ColorWrites::empty() } else { wgpu::ColorWrites::ALL },
        };
        let targets_ids = [Some(color.clone()), Some(ids)];
        // the traced passes' G-buffer beside the colour (rt_composite.rs `use_wgsl`).
        let mut targets_rt: Vec<_> = std::iter::once(Some(color.clone()))
            .chain(self.rt_targets.iter().map(|&format| Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })))
            .collect();
        if self.requests == Some(false) {
            targets_rt.last_mut().unwrap().as_mut().unwrap().write_mask = wgpu::ColorWrites::empty();
        }
        if face_keys {
            targets_rt.push(Some(wgpu::ColorTargetState {
                format: crate::city_probe::shaded::FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::RED,
            }));
        }
        if feedback {
            assert!(rt && !blend && self.sample_count == 1 && !self.debug_ids);
            for t in targets_rt.iter_mut().flatten() { t.write_mask = wgpu::ColorWrites::empty(); }
        }
        let targets = [Some(color)];
        d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<crate::Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &ATTRS,
                })],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                // Footprint rings come in both windings, the GLBs are double
                // sided and drawn under a mirror: draw both faces.
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: crate::DEPTH_FORMAT,
                depth_write_enabled: Some(!blend && !feedback),
                depth_compare: Some(if blend { wgpu::CompareFunction::GreaterEqual } else { wgpu::CompareFunction::Greater }),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: self.sample_count, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some(if rt { "fs_rtg" } else if self.debug_ids { "fs_ids" } else { "fs" }),
                compilation_options: Default::default(),
                targets: if rt { &targets_rt } else if self.debug_ids { &targets_ids } else { &targets },
            }),
            multiview_mask: None,
            cache: None,
        })
    }

    /// (`--city-depth-first`) The depth twin of a class's G-buffer pipeline, from the same module.
    fn solid_pipeline(&self, d: &wgpu::Device, layout: &PipelineLayout, module: &ShaderModule, label: &str) -> RenderPipeline {
        let targets: Vec<_> = std::iter::once(look::HDR_FORMAT).chain(self.rt_targets.iter().copied())
            .map(|format| Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::empty() }))
            .collect();
        d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some(crate::city_solid::VERTEX),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<crate::Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &ATTRS,
                })],
            },
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: crate::DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: crate::city_solid::BIAS,
            }),
            multisample: wgpu::MultisampleState { count: self.sample_count, ..Default::default() },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some(crate::city_solid::FRAGMENT),
                compilation_options: Default::default(),
                targets: &targets,
            }),
            multiview_mask: None,
            cache: None,
        })
    }

    /// A class's source with the G-buffer's outputs, before any route adds its own.
    fn class_source(&self, materials: &[crate::GpuMaterial], class: u32, label: &str, free: bool) -> String {
        let mut class_features = self.features;
        // Do not inline a whole unrelated map and extension evaluator
        // into the pavement fragment. Metal can exhaust compiler memory
        // on the combination even for a view with no pavement visible.
        if class == look::CITY_STREET && !self.street_gltf
            && class_features.pbr.has(crate::brdf::PbrFeatures::MAPS)
        {
            class_features.pbr.0 &= !(crate::brdf::PbrFeatures::MAPS | crate::brdf::PbrFeatures::GLTF);
        }
        class_features.brushed_metal = self.features.brushed_metal && crate::finish::city_uses_brushing(materials, class);
        let raw_csrc = look::with_shader_features(class_features, || look::city_material_source(materials, class, self.glass_active));
        if class == look::CITY_LANDMARK && look::landmark_trim_on() {
            let on = raw_csrc.contains("const SF_LANDMARK_TRIM: bool = true;");
            eprintln!("landmark trim: {label} compiled with SF_LANDMARK_TRIM {} (--landmark-trim)", if on { "on" } else { "off (the look has no AAA detail)" });
        }
        // (`VolumeClasses`) the twin for the class's objects no volume reaches
        let raw_csrc = if free { look::volume_free(raw_csrc) } else { raw_csrc };
        if self.rt_live { rt_composite::ensure_rt_gbuf_wgsl(raw_csrc, self.rt_gi, self.rt_refl_on, self.rt_shad_on) } else { raw_csrc }
    }

    /// When hardware compute `rt_reflect` replaces opaque reflections (`!light_balance`),
    /// strip the unreachable Hi-Z fragment SSR from `fs_rtg` (AGX register pressure),
    /// keeping `CITY_GENERAL` park-lake SSR, `CITY_SPECIAL` interior SSR and the covered
    /// garage decks' SSR (`--garage-lights` with `--ref-lookdev` or an `EO_*` light env).
    fn without_fragment_ssr(&self, class: u32, csrc: &str) -> Option<String> {
        let keep_garage_ssr = class == look::CITY_GENERAL
            && look::shader_features().garage_lights
            && (crate::garage_lights::ref_lookdev() || crate::light_env::current().shader_active());
        (self.strip_frag_ssr_rt && class != look::CITY_SPECIAL && !keep_garage_ssr).then(|| {
            let src = csrc
                .replacen("const LK_FRAG_SSR_COMPLEX: bool = true;", "const LK_FRAG_SSR_COMPLEX: bool = false;", 1)
                .replacen("const LK_RT_OPAQUE_REFL: bool = false;", "const LK_RT_OPAQUE_REFL: bool = true;", 1);
            if class != look::CITY_GENERAL {
                src.replacen("const LK_FRAG_SSR_ANY: bool = true;", "const LK_FRAG_SSR_ANY: bool = false;", 1)
            } else { src }
        })
    }

    /// The source of a class's G-buffer pipeline, without Nanite's ownership test: a pixel
    /// that already knows its face (`--city-bins`) needs none.
    pub(crate) fn traced_source(&self, materials: &[crate::GpuMaterial], class: u32, free: bool) -> String {
        let src = self.class_source(materials, class, "city-bins", free);
        let src = self.without_fragment_ssr(class, &src).unwrap_or(src);
        if self.requests == Some(true) { crate::virtual_texture::visible::source(src) } else { src }
    }

    /// One class and (with the traced passes) its G-buffer twin.
    fn class(&self, d: &wgpu::Device, materials: &[crate::GpuMaterial], class: u32, label: &str, rt_label: &str, free: bool, variant: Variant, shaded: Option<&crate::city_probe::shaded::Builder>) -> (RenderPipeline, Option<RenderPipeline>) {
        let probe = variant != Variant::Original;
        let feedback = matches!(variant, Variant::Feedback | Variant::BatchedFeedback);
        let visible = self.requests == Some(true);
        assert!(!visible || !probe, "the split and probe shaders count pages in the shader");
        // (`--city-depth-first`) no hidden fragment of these shaders counts a page
        let solid = self.solid.as_ref().filter(|_| !probe && (visible || !crate::virtual_texture::enabled()));
        let ct0 = std::time::Instant::now();
        let csrc = self.class_source(materials, class, label, free);
        let visibility = self.visibility_layout.as_ref()
            .filter(|_| owns_camera_faces(class, self.features.park_aaa));
        let layout = visibility.unwrap_or(&self.layout);
        let csrc = variant.fragment_source(csrc, class, visibility.is_some(), visible);
        // The two VT specializations only apply to the G-buffer path.
        let module = (!probe).then(|| crate::pipeline_threads::module(d, Some(label), &csrc));
        let pipe = module.as_ref().map(|m| self.pipeline(d, layout, m, label, false, false));
        if !probe { perf_log::log_shader(label, &csrc, ct0.elapsed().as_secs_f64() * 1e3); }
        let rt_pipe = self.rt_live.then(|| {
            let rt0 = std::time::Instant::now();
            let build = |module: &ShaderModule, src: &str| {
                let p = self.pipeline_for(d, layout, module, rt_label, false, true, feedback, false);
                if let Some(pairs) = solid {
                    pairs.register(&p, self.solid_pipeline(d, layout, module, &format!("solid-{rt_label}")));
                }
                if let Some(builder) = shaded {
                    builder.register(&p, || {
                        // Keep the feedback-only shader's empty output and all
                        // its zero target masks. Only the reader stores keys.
                        let label = format!("face-keys-{rt_label}");
                        let tagged = (!feedback).then(|| {
                            let src = crate::city_probe::shaded::source(src, 1 + self.rt_targets.len(), visibility.is_some());
                            crate::pipeline_threads::module(d, Some(&label), &src)
                        });
                        self.pipeline_for(d, layout, tagged.as_ref().unwrap_or(module), &label, false, true, feedback, true)
                    });
                }
                p
            };
            if let Some(mut rt_csrc) = self.without_fragment_ssr(class, &csrc) {
                if visible { rt_csrc = crate::virtual_texture::visible::source(rt_csrc); }
                if solid.is_some() { rt_csrc = crate::city_solid::source(rt_csrc, visibility.is_some()); }
                if probe || crate::city_probe::vt_null() || crate::city_probe::vt_split() {
                    crate::virtual_texture::specialization::check_control(&rt_csrc, probe, feedback);
                }
                let rt_mod = crate::pipeline_threads::module(&d, Some(rt_label), &rt_csrc);
                let p = build(&rt_mod, &rt_csrc);
                perf_log::log_shader(rt_label, &rt_csrc, rt0.elapsed().as_secs_f64() * 1e3);
                p
            } else {
                if probe || crate::city_probe::vt_null() || crate::city_probe::vt_split() {
                    crate::virtual_texture::specialization::check_control(&csrc, probe, feedback);
                }
                // The forward pipeline keeps the shader counters, so the two no longer share a module.
                let csrc = if visible { crate::virtual_texture::visible::source(csrc) } else { csrc };
                let csrc = if solid.is_some() { crate::city_solid::source(csrc, visibility.is_some()) } else { csrc };
                let module = module.filter(|_| !visible && solid.is_none()).unwrap_or_else(|| crate::pipeline_threads::module(d, Some(rt_label), &csrc));
                let p = build(&module, &csrc);
                perf_log::log_shader(rt_label, &csrc, rt0.elapsed().as_secs_f64() * 1e3);
                p
            }
        });
        // VT specializations request only the second element.
        (pipe.unwrap_or_else(|| rt_pipe.as_ref().expect("VT probe needs a G-buffer").clone()), rt_pipe)
    }

    /// The city's class pipelines, ordered longest-compile-first
    /// (landmark -> special -> glass -> general -> street), and their traced twins.
    pub fn classes(&self, d: &wgpu::Device, materials: &[crate::GpuMaterial], shaded: Option<&crate::city_probe::shaded::Builder>) -> (ClassPipelines, Option<ClassPipelines>) {
        self.build_classes(d, materials, Variant::Original, shaded)
    }

    pub(crate) fn vt_pipelines(&self, d: &wgpu::Device, materials: &[crate::GpuMaterial], writer: bool, shaded: Option<&crate::city_probe::shaded::Builder>) -> Option<crate::virtual_texture::split::Pipelines> {
        if !self.rt_live { return None; }
        let read = self.build_classes(d, materials, Variant::NoWrite, shaded).1?;
        let mut combined_special = false;
        let feedback = if writer && self.special_active && crate::pipeline_threads::deferring_here()
            && !crate::city_probe::enabled() && shaded.is_none()
        {
            // Keep explicit split experiments on their requested pipelines.
            // In normal play isolate just the Metal worker that can fail
            // after the backend's fresh, standalone and for-size retries.
            let other = Self { special_active: false, ..self.clone() };
            let mut classes = other.build_classes(d, materials, Variant::Feedback, None).1?;
            let special = crate::pipeline_threads::checked(d, || {
                Ok(self.class(d, materials, look::CITY_SPECIAL, "draw-opaque-special",
                    SPECIAL_WRITER, false, Variant::Feedback, None).0)
            });
            classes.special = special_writer(special).unwrap_or_else(|e| panic!("{e}"));
            combined_special = classes.special.is_none();
            Some(classes)
        } else if writer {
            Some(self.build_classes(d, materials, Variant::Feedback, shaded).1?)
        } else { None };
        Some(crate::virtual_texture::split::Pipelines { read, feedback, combined_special })
    }

    pub(crate) fn active_vt(&self, d: &wgpu::Device, materials: &[crate::GpuMaterial],
        original: &ClassPipelines, shaded: Option<&crate::city_probe::shaded::Builder>,
    ) -> Option<crate::virtual_texture::split::Active> {
        let pipes = self.vt_pipelines(d, materials, true, shaded)?;
        let mut split = crate::virtual_texture::split::Active::new(original, pipes)?;
        if crate::city_probe::batch_study() && self.volume_classes {
            let label = "vt-batch-draw-opaque-rt-street-free";
            split.batch = self.class(d, materials, look::CITY_STREET, label, label, true, Variant::BatchedFeedback, shaded).1;
        }
        Some(split)
    }

    fn build_classes(&self, d: &wgpu::Device, materials: &[crate::GpuMaterial], variant: Variant, shaded: Option<&crate::city_probe::shaded::Builder>) -> (ClassPipelines, Option<ClassPipelines>) {
        let build = |class, label, rt_label: &str, free| {
            let control_label;
            let rt_label = if variant != Variant::Original {
                let purpose = if variant == Variant::Feedback { "feedback" } else { "control" };
                control_label = format!("vt-{purpose}-{rt_label}");
                &control_label
            } else { rt_label };
            self.class(d, materials, class, label, rt_label, free, variant, shaded)
        };
        let (landmark, rt_landmark) = build(look::CITY_LANDMARK, "draw-opaque-landmark", "draw-opaque-rt-landmark", false);
        let (special, rt_special) = if self.special_active {
            let (s, rs) = build(look::CITY_SPECIAL, "draw-opaque-special", "draw-opaque-rt-special", false);
            (Some(s), rs)
        } else {
            (None, None)
        };
        let (glass, rt_glass) = if self.glass_active {
            let (g, rg) = build(look::CITY_GLASS, "draw-opaque-glass", "draw-opaque-rt-glass", false);
            (Some(g), rg)
        } else {
            (None, None)
        };
        let (general, rt_general) = build(look::CITY_GENERAL, "draw-opaque-general", "draw-opaque-rt-general", false);
        // (`VolumeClasses`) general and street as they are for objects a volume can reach,
        // and their volume-free twins for the rest of each class.
        let (general, rt_general, general_near, rt_general_near) = if self.volume_classes {
            let (gf, rgf) = build(look::CITY_GENERAL, "draw-opaque-general-free", "draw-opaque-rt-general-free", true);
            (gf, rgf, Some(general), rt_general)
        } else {
            (general, rt_general, None, None)
        };
        let (street, rt_street, street_near, rt_street_near) = if self.volume_classes {
            let (sf, rsf) = build(look::CITY_STREET, "draw-opaque-street-free", "draw-opaque-rt-street-free", true);
            let (sn, rsn) = build(look::CITY_STREET, "draw-opaque-street", "draw-opaque-rt-street", false);
            (sf, rsf, Some(sn), rsn)
        } else {
            let (st, rst) = build(look::CITY_STREET, "draw-opaque-street", "draw-opaque-rt-street", false);
            (st, rst, None, None)
        };
        let std_cp = ClassPipelines { general, street, landmark, special, glass, general_near, street_near };
        let rt_cp = self.rt_live.then(|| ClassPipelines {
            general: rt_general.expect("rt general"),
            street: rt_street.expect("rt street"),
            landmark: rt_landmark.expect("rt landmark"),
            special: rt_special,
            glass: rt_glass,
            general_near: rt_general_near,
            street_near: rt_street_near,
        });
        (std_cp, rt_cp)
    }
}

/// What the renderer keeps with `EO_LIVE_GAME=1`.
pub(crate) struct LiveGame {
    pub recipe: Arc<CityRecipe>,
    pub materials: Arc<Vec<crate::GpuMaterial>>,
    current: Mutex<Option<Arc<GamePipes>>>,
}

impl LiveGame {
    pub fn new(recipe: Arc<CityRecipe>, materials: &[crate::GpuMaterial]) -> Self {
        Self { recipe, materials: Arc::new(materials.to_vec()), current: Mutex::new(None) }
    }
    pub fn current(&self) -> Option<Arc<GamePipes>> {
        self.current.lock().unwrap().clone()
    }
}

/// One complete set of replacement pipelines for the play frame. A `None`
/// member keeps the host's pipeline for that pass.
#[derive(Default)]
pub struct GamePipes {
    pub(crate) city: Option<(ClassPipelines, Option<ClassPipelines>)>,
    pub(crate) sky: Option<RenderPipeline>,
    pub(crate) post: Option<RenderPipeline>,
    /// Pass families rebuilt, for the status.
    pub rebuilt: Vec<&'static str>,
}

/// The recipe a worker thread can compile the play frame's pipelines with.
#[derive(Clone)]
pub struct GameCompiler {
    pub(crate) recipe: Arc<CityRecipe>,
    pub(crate) materials: Arc<Vec<crate::GpuMaterial>>,
    pub(crate) has_classes: bool,
}

impl GameCompiler {
    pub(crate) fn city(&self, d: &wgpu::Device) -> Option<(ClassPipelines, Option<ClassPipelines>)> {
        self.has_classes.then(|| self.recipe.classes(d, &self.materials, None))
    }
}

impl crate::Renderer {
    /// (`EO_LIVE_GAME=1`) the recipe a reload worker compiles real-frame
    /// pipelines with; None when the switch is off.
    pub fn live_game_compiler(&self) -> Option<GameCompiler> {
        self.live_game.as_ref().map(|l| GameCompiler {
            recipe: l.recipe.clone(),
            materials: l.materials.clone(),
            has_classes: self.class_pipelines.is_some(),
        })
    }

    /// Install (Some) or revert to the host's pipelines (None). Call between
    /// frames: the next `render` reads the version once for the whole frame.
    pub fn set_live_game(&self, pipes: Option<Arc<GamePipes>>) -> bool {
        match &self.live_game {
            Some(l) => {
                *self.look.live_post.lock().unwrap() = pipes.as_ref().and_then(|p| p.post.clone());
                *l.current.lock().unwrap() = pipes;
                true
            }
            None => false,
        }
    }

    /// (the A/B jobs) Take the watched version out of the frame; `set_live_game` puts it back.
    pub fn take_live_game(&self) -> Option<Arc<GamePipes>> {
        let pipes = self.live_game.as_ref()?.current();
        self.set_live_game(None);
        pipes
    }

    pub fn live_game_active(&self) -> bool {
        self.live_game.as_ref().is_some_and(|l| l.current.lock().unwrap().is_some())
    }
}

impl crate::Renderer {
    /// The passes a shader rebuild does not make anew count their frames from 0 again, so two
    /// pictures of one view draw the same dither and ray seeds (the lab, with `align_frame_phase`).
    pub fn lab_restart_frames(&self) {
        if let Some(c) = &self.rt_contact {
            c.restart();
        }
        if let Some(t) = self.hlod_trees.get() {
            t.restart_phase();
        }
        if let Some(h) = self.agents.get().and_then(|a| a.hero()) {
            h.restart_frames();
        }
    }
}
