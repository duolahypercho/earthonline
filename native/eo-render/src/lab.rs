//! The resident shader lab (eo-app `EO_LAB_DIR`, bench/lab.rs): run-time toggles a
//! job sets per side, and rebuilding the traced passes from the shader sources
//! now in force (`shader_src::set_overlay`), without reloading the world.
//!
//! Nothing here runs unless the lab calls it: a normal run reads no toggle
//! (each falls back to its `EO_LAB_<NAME>` variable, unset: the caller's default).

use std::collections::{BTreeSet, HashMap};
use std::sync::RwLock;

/// The toggles the lab set for the side being drawn (None outside the lab).
static TOGGLES: RwLock<Option<HashMap<String, String>>> = RwLock::new(None);

/// The toggle names code has asked for since `take_asked`, while the lab draws.
static ASKED: RwLock<BTreeSet<String>> = RwLock::new(BTreeSet::new());

/// (the lab) The names asked for since the last call: a job's toggle outside them did nothing.
pub fn take_asked() -> BTreeSet<String> {
    std::mem::take(&mut *ASKED.write().unwrap_or_else(|e| e.into_inner()))
}

/// The toggles are the process's: a test that sets them holds this while it does, since tests
/// run side by side. Taking it clears what a failed test left.
#[cfg(test)]
pub(crate) fn test_toggles() -> std::sync::MutexGuard<'static, ()> {
    static HELD: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let held = HELD.lock().unwrap_or_else(|e| e.into_inner());
    set_toggles(None);
    held
}

/// (the lab) The toggles in force from the next frame: `name=value` pairs of a job's side.
pub fn set_toggles(toggles: Option<HashMap<String, String>>) {
    *TOGGLES.write().unwrap_or_else(|e| e.into_inner()) = toggles;
}

/// A run-time toggle: the lab's value for this side, else the variable
/// `EO_LAB_<NAME>` (uppercased), else None. Cheap enough to read every frame.
pub fn toggle(name: &str) -> Option<String> {
    if let Some(map) = TOGGLES.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
        if !ASKED.read().unwrap_or_else(|e| e.into_inner()).contains(name) {
            ASKED.write().unwrap_or_else(|e| e.into_inner()).insert(name.to_string());
        }
        return map.get(name).cloned();
    }
    std::env::var(format!("EO_LAB_{}", name.to_ascii_uppercase())).ok()
}

/// `toggle` read as a number (decimal, or hex with `0x`); `default` when unset or unreadable.
pub fn toggle_u32(name: &str, default: u32) -> u32 {
    toggle(name)
        .and_then(|v| {
            let v = v.trim();
            match v.strip_prefix("0x") {
                Some(h) => u32::from_str_radix(h, 16).ok(),
                None => v.parse().ok(),
            }
        })
        .unwrap_or(default)
}

/// `toggle` read as on / off (`1`, `true`, `on`, `yes`); `default` when unset.
pub fn toggle_bool(name: &str, default: bool) -> bool {
    toggle(name).map_or(default, |v| matches!(v.trim(), "1" | "true" | "on" | "yes"))
}

/// (measuring only) The parts of a frame a job's side leaves out with `pass_skip` (these bits
/// added up), for what each costs. The picture is then wrong. A timed pass that is left out
/// still writes its slots.
pub(crate) mod part {
    pub const SURFACE_CACHE: u32 = 1;
    pub const RADIANCE_CACHE: u32 = 1 << 1;
    pub const LAMPS: u32 = 1 << 2;
    pub const PROBE_TRACE: u32 = 1 << 3;
    /// The light of the probes' hits, with their rays traced (`--ray-waves`).
    pub const PROBE_LIGHT: u32 = 1 << 4;
    pub const INTEGRATE: u32 = 1 << 5;
    /// The listed receivers' own rays and their light, with the listing done (`--ray-waves`).
    pub const LIST: u32 = 1 << 6;
    pub const LIST_LIGHT: u32 = 1 << 7;
    pub const GI_FILTER: u32 = 1 << 8;
    pub const REFLECTIONS: u32 = 1 << 9;
    pub const SUN_SHADOW: u32 = 1 << 10;
    pub const LIGHT_FIELD: u32 = 1 << 11;
    pub const CONTACT: u32 = 1 << 12;
    pub const AGENT_CONTACT: u32 = 1 << 13;
    pub const CAR_PROBES: u32 = 1 << 14;
    pub const SKY_PYRAMID: u32 = 1 << 15;
    pub const AO: u32 = 1 << 16;
    /// The light of the reflection rays, with the rays traced (`--reflect-waves`).
    pub const REFLECT_LIGHT: u32 = 1 << 17;
    /// (a near person) the hair's compute skinning and sway; its draw order; its deep opacity
    /// map; the close-up scalp's coverage and shading; the near people's key shadow; their
    /// subsurface passes.
    pub const HAIR_SIM: u32 = 1 << 18;
    pub const HAIR_ORDER: u32 = 1 << 19;
    pub const HAIR_DOM: u32 = 1 << 20;
    pub const HAIR_SCALP: u32 = 1 << 21;
    pub const HERO_INSET: u32 = 1 << 22;
    pub const HERO_SSS: u32 = 1 << 23;
    /// Every bit above, for the test that no two share one.
    #[cfg(test)]
    pub const ALL: [u32; 24] = [SURFACE_CACHE, RADIANCE_CACHE, LAMPS, PROBE_TRACE, PROBE_LIGHT, INTEGRATE, LIST, LIST_LIGHT, GI_FILTER,
        REFLECTIONS, SUN_SHADOW, LIGHT_FIELD, CONTACT, AGENT_CONTACT, CAR_PROBES, SKY_PYRAMID, AO, REFLECT_LIGHT, HAIR_SIM, HAIR_ORDER,
        HAIR_DOM, HAIR_SCALP, HERO_INSET, HERO_SSS];
}

/// Whether this side leaves `part` out.
pub(crate) fn leaves_out(part: u32) -> bool {
    toggle_u32("pass_skip", 0) & part != 0
}

#[cfg(test)]
thread_local! { static TEST_LAB: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

/// (tests) The resident lab for this thread alone, inside `body`.
#[cfg(test)]
pub(crate) fn with_lab<R>(body: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) { TEST_LAB.set(self.0); }
    }
    let _restore = Restore(TEST_LAB.replace(true));
    body()
}

/// Whether this process is the resident lab (`EO_LAB_DIR`): the renderer then keeps what it
/// needs to build its city pipelines again.
pub fn enabled() -> bool {
    #[cfg(test)]
    if TEST_LAB.get() {
        return true;
    }
    KEEP_BUILDERS.load(std::sync::atomic::Ordering::Relaxed) || std::env::var_os("EO_LAB_DIR").is_some()
}

static KEEP_BUILDERS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// (tests) Renderers made from now on keep their builders as the lab's do (`enabled`).
/// Pipelines built again from the same input are reused too (`pipeline_threads::set_reuse`).
pub fn keep_builders(on: bool) {
    KEEP_BUILDERS.store(on, std::sync::atomic::Ordering::Relaxed);
    crate::pipeline_threads::set_reuse(on);
}

/// A part's pipelines' builder, kept only in the lab (`enabled`): what it builds again from the
/// shader sources in force.
pub(crate) type Builder<T> = Option<Box<dyn Fn() -> T + Send + Sync>>;

/// `s` kept for the process, once per distinct text (sources composed again in the lab).
pub(crate) fn intern(s: String) -> &'static str {
    static KEPT: std::sync::Mutex<Option<std::collections::HashSet<&'static str>>> = std::sync::Mutex::new(None);
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    let kept = kept.get_or_insert_default();
    if let Some(&k) = kept.get(s.as_str()) {
        return k;
    }
    let k: &'static str = Box::leak(s.into_boxed_str());
    kept.insert(k);
    k
}

/// Build with `f` once; keep `f` (the lab) to build again.
pub(crate) fn built<T>(f: impl Fn() -> T + Send + Sync + 'static) -> (T, Builder<T>) {
    let v = f();
    (v, enabled().then(|| Box::new(f) as Box<dyn Fn() -> T + Send + Sync>))
}

/// A compute pipeline built again from `src` at `entry`, over the first `groups` bind group
/// layouts of `old` (the pipeline it replaces).
pub(crate) fn compute_again(d: &wgpu::Device, old: &wgpu::ComputePipeline, groups: u32, label: &str, src: String, entry: &str) -> wgpu::ComputePipeline {
    let bgls: Vec<wgpu::BindGroupLayout> = (0..groups).map(|i| old.get_bind_group_layout(i)).collect();
    let refs: Vec<Option<&wgpu::BindGroupLayout>> = bgls.iter().map(Some).collect();
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &refs, immediate_size: 0 });
    let module = crate::pipeline_threads::module(&d, Some(label), &src);
    d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(label), layout: Some(&layout), module: &module, entry_point: Some(entry), compilation_options: Default::default(), cache: None })
}

/// The city's class pipelines' builder (lib.rs `city_classes`): plain and G-buffer sets.
pub(crate) type CityBuild = Box<dyn Fn() -> (crate::ClassPipelines, Option<crate::ClassPipelines>, Glass, CityVariants) + Send + Sync>;

/// These variants refer to exact city pipeline handles. A lab side must
/// install and retire them with those handles, including on a rollback.
#[derive(Default)]
pub(crate) struct CityVariants {
    pub split: Option<crate::virtual_texture::split::Active>,
    pub control: Option<crate::virtual_texture::split::Pipelines>,
    pub shaded: Option<crate::city_probe::shaded::Pipelines>,
    pub counting: Option<crate::ClassPipelines>,
}

/// The glass's pipelines: (`--glass-rt`) the traced one, the plain blend.
type Glass = (Option<wgpu::RenderPipeline>, wgpu::RenderPipeline);

/// One build of the city's class pipelines, the far layer's (HLOD) draw, the lawn blades' and
/// sward's draws, the props' draws, the agents' pipelines (cars, people, trains: colour, the
/// traced G-buffer receiver, velocity, shadow, cull, bores, traced cars), the sky's and post
/// passes' (dome, post, photo finish, cinematic, the cloud volume and its reconstruction, the
/// clouds' passes, the resolve, the bloom, the screen occlusion and its gather and filter), the
/// glass's blend draws and the water's pipelines, and (`More`) the far trees, lamp shadows, far
/// shore, decals, ocean life, the city's cull, the hybrid rooms, the far shadow map, the far
/// lamps, the liquid, the landmarks' wires, the probes and photo mode, swapped in and out whole. A part the renderer
/// did not have when the set was built (agents attached later) is None and leaves the
/// renderer's own in place.
pub struct CitySet(
    Option<crate::ClassPipelines>,
    Option<crate::ClassPipelines>,
    Option<wgpu::RenderPipeline>,
    crate::groundcover::LabGround,
    Option<crate::props::LabPropDraws>,
    Option<crate::agents::LabAgentDraws>,
    Option<crate::look::LabLookPipes>,
    Glass,
    Option<crate::water::LabWaterPipes>,
    More,
);

/// (stage 2) The set's other parts: each None where the renderer has not got it.
#[derive(Default)]
pub(crate) struct More {
    variants: CityVariants,
    far_trees: Option<crate::hlod_trees::LabFarTrees>,
    /// the city's cull: its levels, the cull, the late cull.
    city_cull: Option<[wgpu::ComputePipeline; 3]>,
    lamp_shadow: Option<crate::light_shadow::LabLampShadow>,
    far_shore: Option<wgpu::RenderPipeline>,
    mesh_decals: Option<wgpu::RenderPipeline>,
    ocean_life: Option<wgpu::RenderPipeline>,
    hybrid_rooms: Option<crate::hybrid_rooms::HrPipes>,
    far_shadow: Option<crate::far_shadow::FarPipes>,
    far_lamps: Option<wgpu::RenderPipeline>,
    liquid: Option<[wgpu::ComputePipeline; 2]>,
    wires: Option<(wgpu::RenderPipeline, Option<wgpu::RenderPipeline>)>,
    /// the scene probe, (`--npc-hero`) the hero probe, (`--probe-sky`) the probe grid's sky.
    probes: Option<Probes>,
    photo_mode: Option<[wgpu::ComputePipeline; 5]>,
}

type Probes = (crate::probe::LabProbe, Option<([wgpu::ComputePipeline; 4], wgpu::RenderPipeline)>, Option<[wgpu::ComputePipeline; 2]>);

/// The traced passes a renderer has (`lab_rebuild_traced`): radiance cache, ReSTIR DI, the
/// G-buffer and composite, the diffuse light, the reflections, the sun shadows.
pub(crate) type TracedPasses = [bool; 6];

impl crate::Renderer {
    /// (the lab) The city's class pipelines built again from the shader sources in force
    /// (None: this renderer has no classes, or is not the lab's). Every part is built before
    /// anything is swapped: a compile error (the caller's error scope) or a panic leaves the
    /// pipelines in use as they are.
    pub fn lab_city_build(&self) -> Option<CitySet> {
        self.lab_city.as_ref().map(|b| {
            let (p, rt, glass, variants) = b();
            CitySet(
                Some(p),
                rt,
                self.hlod.get().and_then(|h| h.lab_draw_build()),
                self.groundcover.lab_draw_build(),
                self.props.get().and_then(|p| p.lab_draws_build()),
                self.agents.get().and_then(|a| a.lab_draws_build()),
                Some(self.look.lab_pipes_build(self.gpu_device(), self.sample_count, self.debug_ids)),
                glass,
                self.water.get().and_then(|w| w.lab_pipes_build()),
                More {
                    variants,
                    far_trees: self.hlod_trees.get().and_then(|t| t.lab_pipes_build()),
                    lamp_shadow: self.light_shadow.lab_pipes_build(),
                    far_shore: self.farshore.get().and_then(|f| f.lab_pipe_build()),
                    mesh_decals: self.mesh_decals.get().and_then(|m| m.lab_pipe_build()),
                    ocean_life: self.ocean_life.get().and_then(|o| o.lab_pipe_build()),
                    hybrid_rooms: self.hybrid_rooms.as_ref().and_then(|h| h.lab_pipes_build()),
                    far_shadow: self.far_shadow.lab_pipes_build(),
                    far_lamps: self.hlod_lights.get().and_then(|l| l.lab_pipe_build()),
                    liquid: self.liquid.lab_pipes_build(self.gpu_device()),
                    wires: self.landmarks.get().and_then(|l| l.lab_pipes_build()),
                    photo_mode: Some(self.photo_mode.lab_pipes_build()),
                    probes: self.lab_probe_face.as_ref().map(|face| {
                        let make = |quiet| {
                            let src = crate::look::with_shader_features(face.0, || crate::look::city_material_probe_variant(face.4, quiet));
                            crate::pipeline_threads::module(self.gpu_device(), Some("draw-probe.wgsl"), &src)
                        };
                        let launched = crate::quiet_probe_faces::on();
                        let (module, other) = (make(launched), make(!launched));
                        (self.probe.lab_pipes_build(face, &module, &other), self.hero_probe.as_ref().map(|h| h.lab_pipes_build(self.gpu_device(), face, &module)), self.probe_grid.lab_pipes_build())
                    }),
                    city_cull: self.lab_cull.map(|(c, v)| {
                        let (d, src) = (self.gpu_device(), crate::city_cull_source(c, v));
                        [
                            compute_again(d, &self.lod_pipeline, 1, "cull.wgsl", src.clone(), "lod"),
                            compute_again(d, &self.cull_pipeline, 1, "cull.wgsl", src.clone(), "cull"),
                            compute_again(d, &self.late_pipeline, 2, "cull.wgsl", src, "cull_late"),
                        ]
                    }),
                },
            )
        })
    }

    /// (the lab) Which of the parts that arrive while the game loads are here: a bit each. What
    /// `lab_city_build` builds without one of them says nothing about it.
    pub fn lab_parts(&self) -> u32 {
        [
            self.hlod.get().is_some(),
            self.props.get().is_some(),
            self.agents.get().is_some(),
            self.water.get().is_some(),
            self.hlod_trees.get().is_some(),
            self.farshore.get().is_some(),
            self.mesh_decals.get().is_some(),
            self.ocean_life.get().is_some(),
            self.hlod_lights.get().is_some(),
            self.landmarks.get().is_some(),
        ]
        .iter()
        .enumerate()
        .map(|(i, on)| (*on as u32) << i)
        .sum()
    }

    /// (the lab) Draw the city with `set` from now on; returns the set it drew with.
    pub fn lab_city_swap(&mut self, set: CitySet) -> CitySet {
        let hlod = match (set.2, self.hlod.get_mut()) {
            (Some(p), Some(h)) => Some(h.lab_draw_swap(p)),
            _ => None,
        };
        let lawn = self.groundcover.lab_draw_swap(set.3);
        let props = match (set.4, self.props.get_mut()) {
            (Some(p), Some(g)) => Some(g.lab_draws_swap(p)),
            _ => None,
        };
        let agents = match (set.5, self.agents.get_mut()) {
            (Some(p), Some(a)) => Some(a.lab_draws_swap(p)),
            _ => None,
        };
        let look = set.6.map(|p| self.look.lab_pipes_swap(p));
        let glass = (std::mem::replace(&mut self.blend_rt_pipeline, set.7.0), std::mem::replace(&mut self.blend_pipeline, set.7.1));
        let water = match (set.8, self.water.get_mut()) {
            (Some(p), Some(w)) => Some(w.lab_pipes_swap(p)),
            _ => None,
        };
        let m = set.9;
        let more = More {
            far_trees: match (m.far_trees, self.hlod_trees.get_mut()) {
                (Some(p), Some(t)) => Some(t.lab_pipes_swap(p)),
                _ => None,
            },
            lamp_shadow: m.lamp_shadow.map(|p| self.light_shadow.lab_pipes_swap(p)),
            far_shore: match (m.far_shore, self.farshore.get_mut()) {
                (Some(p), Some(f)) => Some(f.lab_pipe_swap(p)),
                _ => None,
            },
            ocean_life: match (m.ocean_life, self.ocean_life.get_mut()) {
                (Some(p), Some(o)) => Some(o.lab_pipe_swap(p)),
                _ => None,
            },
            mesh_decals: match (m.mesh_decals, self.mesh_decals.get_mut()) {
                (Some(p), Some(f)) => Some(f.lab_pipe_swap(p)),
                _ => None,
            },
            hybrid_rooms: match (m.hybrid_rooms, self.hybrid_rooms.as_mut()) {
                (Some(p), Some(h)) => Some(h.lab_pipes_swap(p)),
                _ => None,
            },
            far_shadow: m.far_shadow.map(|p| self.far_shadow.lab_pipes_swap(p)),
            far_lamps: match (m.far_lamps, self.hlod_lights.get_mut()) {
                (Some(p), Some(l)) => Some(l.lab_pipe_swap(p)),
                _ => None,
            },
            liquid: m.liquid.map(|p| self.liquid.lab_pipes_swap(p)),
            photo_mode: m.photo_mode.map(|p| self.photo_mode.lab_pipes_swap(p)),
            probes: m.probes.map(|(p, h, g)| {
                (
                    self.probe.lab_pipes_swap(p),
                    match (h, self.hero_probe.as_mut()) {
                        (Some(n), Some(hp)) => Some(hp.lab_pipes_swap(n)),
                        (n, _) => n,
                    },
                    g.map(|g| self.probe_grid.lab_pipes_swap(g)),
                )
            }),
            wires: match (m.wires, self.landmarks.get_mut()) {
                (Some(p), Some(l)) => Some(l.lab_pipes_swap(p)),
                _ => None,
            },
            city_cull: m.city_cull.map(|[a, b, c]| {
                use std::mem::replace as r;
                [r(&mut self.lod_pipeline, a), r(&mut self.cull_pipeline, b), r(&mut self.late_pipeline, c)]
            }),
            // Exchange these last. No fallible builder or unrelated pass
            // may run between this exchange and switching the city handles.
            variants: CityVariants {
                split: std::mem::replace(&mut self.vt_split, m.variants.split),
                control: std::mem::replace(&mut self.vt_control, m.variants.control),
                shaded: std::mem::replace(&mut self.city_shaded, m.variants.shaded),
                counting: std::mem::replace(&mut self.vt_counting, m.variants.counting),
            },
        };
        CitySet(std::mem::replace(&mut self.class_pipelines, set.0), std::mem::replace(&mut self.class_rt_pipelines, set.1), hlod, lawn, props, agents, look, glass, water, more)
    }

    /// (the lab) Build the traced passes again from the shader sources in force:
    /// the radiance cache, ReSTIR DI, the G-buffer and composite, the diffuse
    /// light, the reflections and the sun shadows; only those this renderer has.
    /// Their targets and histories start empty, as on a first frame; the traced
    /// scene (acceleration structures and its own pipelines) is kept. The names rebuilt.
    /// The passes the renderer had the first time are remembered (`lab_traced`): a rebuild
    /// that panicked half-way, with the later passes taken and not made, brings them back.
    pub fn lab_rebuild_traced(&mut self) -> anyhow::Result<Vec<&'static str>> {
        let d = self.gpu_device().clone();
        let q = self.queue.clone();
        let Some(scene) = self.rt_scene.as_ref() else {
            return Ok(vec![]);
        };
        let f = crate::look::shader_features();
        let rt_refl_on = (f.rt_reflect || f.glass_rt) && !f.pt_specular;
        let mut rebuilt = vec![];
        let now = [self.radiance_cache.is_some(), self.restir_di.is_some(), self.rt_composite.is_some(), self.rt_gi.is_some(), self.rt_reflect.is_some(), self.rt_shadow.is_some()];
        let known = self.lab_traced.unwrap_or(now);
        let had: TracedPasses = std::array::from_fn(|i| known[i] || now[i]);
        self.lab_traced = Some(had);
        // the old objects go first: their targets are freed before the new ones are made.
        (self.radiance_cache, self.restir_di, self.rt_composite, self.rt_gi, self.rt_reflect, self.rt_shadow) = (None, None, None, None, None, None);
        // (tests, lab toggle `traced_stop_after`) a rebuild that stops half-way: a panic once this many are made.
        let stop_after = toggle_u32("traced_stop_after", u32::MAX) as usize;
        let step = |rebuilt: &Vec<&str>| assert!(rebuilt.len() < stop_after, "(lab toggle traced_stop_after) the rebuild stopped after {rebuilt:?}");
        if had[0] {
            self.radiance_cache = Some(crate::radiance_cache::RadianceCache::new(&d, scene));
            rebuilt.push("radiance_cache");
            step(&rebuilt);
        }
        self.rc_frame.store(0, std::sync::atomic::Ordering::Relaxed);
        if had[1] {
            let pass = crate::restir_di::RestirDi::new_with_sky(&d, 1, 1, scene, Some(&self.look.sky.uniform));
            self.restir_di = Some(std::sync::Mutex::new(crate::RestirState { pass, device: d.clone(), prev_vp: glam::Mat4::IDENTITY.to_cols_array_2d(), frame_idx: 0 }));
            rebuilt.push("restir_di");
            step(&rebuilt);
        }
        let rc_bgl = self.radiance_cache.as_ref().map(|rc| rc.sample_bind_group_layout());
        if had[2] {
            self.rt_composite = Some(crate::rt_composite::RtComposite::new_with_interiors_and_rc(
                &d,
                &q,
                self.look.look_buffer(),
                Some(self.look.interior_volumes_buffer()),
                rc_bgl,
                f.rt_gi || f.path_trace || f.pt_restir_di,
                rt_refl_on || f.path_trace || f.pt_restir_di,
                f.rt_shadows,
            ));
            rebuilt.push("rt_composite");
            step(&rebuilt);
        }
        if had[3] {
            self.rt_gi = Some(crate::rt_gi::RtGi::new_with_radiance_cache(&d, &q, scene, rc_bgl));
            rebuilt.push("rt_gi");
            step(&rebuilt);
        }
        if had[4] {
            let r = crate::rt_reflect::RtReflect::new_with_cache(&d, &q, scene, self.radiance_cache.as_ref(), self.rt_gi.as_ref().and_then(|gi| gi.hit_cells()));
            if f.glass_rt {
                r.set_glass_rt(true);
            }
            self.rt_reflect = Some(r);
            rebuilt.push("rt_reflect");
            step(&rebuilt);
        }
        if had[5] {
            self.rt_shadow = Some(crate::rt_shadow::RtShadow::new(&d, &q, scene));
            rebuilt.push("rt_shadow");
        }
        Ok(rebuilt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toggles_read_the_lab_map_then_nothing_else() {
        let _toggles = crate::lab::test_toggles();
        set_toggles(Some(HashMap::from([("rest_skip".to_string(), "0x21".to_string()), ("on".to_string(), "yes".to_string())])));
        assert_eq!(toggle_u32("rest_skip", 0), 0x21);
        assert!(toggle_bool("on", false));
        assert_eq!(toggle_u32("missing", 7), 7);
        let sky = crate::sky::SkyOptions::default();
        set_toggles(Some(HashMap::from([("cloud_lab".into(), "true".into())])));
        let on = sky.with_lab_overrides();
        assert_eq!(on, crate::sky::SkyOptions { cloud_lab: true, ..sky });
        set_toggles(Some(HashMap::from([("cloud_lab".into(), "false".into())])));
        assert_eq!(on.with_lab_overrides(), sky);
        set_toggles(None);
        assert_eq!(toggle("rest_skip"), std::env::var("EO_LAB_REST_SKIP").ok());
    }
}

/// .wgsl files (relative to src/) and the parts of the frame that read them but are not built
/// again by `lab_city_build` or `lab_rebuild_traced`: an edit to one is only partly applied.
/// Kept by hand; `every_shader_file_is_rebuilt_or_listed` (tests/lab_rebuild.rs) checks that
/// no file is forgotten, not that a shared file lists every reader.
pub const NOT_REBUILT: &[(&str, &[&str])] = &[
    // read by the rebuilt pipelines and by these too (look.rs `look_common_source`)
    ("look_common.wgsl", COMMON),
    ("sky_common.wgsl", SKY_COMMON),
    ("sky_atmo.wgsl", COMMON),
    ("finish.wgsl", COMMON),
    ("surface_frame.wgsl", COMMON),
    ("cladding.wgsl", COMMON),
    // Rebuilding the traced consumers keeps the scene-owned capture,
    // radiosity pipelines and renderer-owned closest depth pyramid.
    ("lumen/scene.wgsl", &[LUMEN_CARDS]),
    ("lumen/scene_capture.wgsl", &[LUMEN_CARDS]),
    ("lumen/radiosity.wgsl", &[LUMEN_CARDS]),
    ("lumen/closest.wgsl", &["the Lumen closest depth pyramid"]),
    ("rt_scene.wgsl", &[LUMEN_CARDS]),
    ("lumen/radiance_interpolation.wgsl", &["the light field"]),
    ("light_field.wgsl", &["the light field"]),
    ("light_field/support.wgsl", &["the compiled light field support recorder"]),
    ("light_field/posed.wgsl", &["the compiled light field receiver test"]),
    ("light_field/history.wgsl", &["the light field's kept link answers (`--light-field-link-history`)"]),
    ("virtual_shadow.wgsl", &["the virtual shadow page cache"]),
    ("virtual_shadow_cull.wgsl", &["virtual shadow caster culling"]),
    ("rt_skin.wgsl", &["the scene's skinned acceleration structures"]),
    ("rt_scene/grove.wgsl", &["the scene's grove acceleration structures"]),
    ("rt_scene/wind.wgsl", &["wind deformation of traced leaves"]),
    ("rt_scene/wind/witness.wgsl", &["the wind leaf card recorder"]),
    ("rt_scene/wind/witness/sun.wgsl", &["the compiled primary sun recorder"]),
    ("people_strands/order.wgsl", STRANDS),
    ("people_strands/stacks.wgsl", STRANDS),
    ("people_strands/stacks_draw.wgsl", STRANDS),
    ("city_probe/scalp/measured.wgsl", STRANDS),
    ("virtual_texture/visible.wgsl", &["the visible page request tally"]),
    ("lawn_blades_pages.wgsl", &["the paged lawn LOD selector"]),
    ("lawn_blades_shared.wgsl", PAGED_LAWN),
    ("lawn_blades_draw.wgsl", PAGED_LAWN),
    ("lawn_blades_clump_draw.wgsl", PAGED_LAWN),
    ("lawn_blades_sward_draw.wgsl", PAGED_LAWN),
    ("clump_sward.wgsl", PAGED_LAWN),
    ("one_lawn.wgsl", PAGED_LAWN),
    ("grass_field.wgsl", PAGED_LAWN),
    ("occlusion.wgsl", &["the paged lawn LOD selector"]),
    ("look_shadow_draw.wgsl", &["virtual shadow caster culling"]),
    ("agents_common.wgsl", &["the traced pose matcher"]),
    ("agents_types.wgsl", &["the traced pose matcher"]),
    ("props_types.wgsl", &["traced grove and wind geometry"]),
    ("props_instance.wgsl", &["traced grove and wind geometry"]),
    ("lawn_blades_passes.wgsl", &["the paged lawn shadow and velocity passes"]),
    // The regional renderer outlives the city's lab pipeline swaps.
    ("farshore.wgsl", REGION),
    ("far_canopy.wgsl", REGION),
    ("virtual_texture.wgsl", REGION),
    ("planet/ground.wgsl", REGION),
    ("planet/ground_receiver.wgsl", REGION),
    ("planet/lighting.wgsl", REGION),
    ("planet/ground/paths.wgsl", REGION),
    ("planet/ground/paths_query.wgsl", REGION),
    ("planet/ground/paths_table.wgsl", REGION),
    ("planet/ground/regional_roots.wgsl", REGION),
    ("planet/ground/paths/trace.wgsl", &["regional path trace inputs"]),
    // the city's material (look.rs `city_shader_source`)
    ("draw.wgsl", CITY),
    ("look_light.wgsl", CITY),
    ("sky_light_core.wgsl", CITY),
    ("brushed.wgsl", CITY),
    ("tree_tone.wgsl", CITY),
    // compiled into the program (include_str!): no edit reaches any part
    ("rt_sharc.wgsl", &["the SHaRC radiance cache"]),
    ("rt_sharc_sample.wgsl", &["the SHaRC radiance cache"]),
    ("lab_smoke.wgsl", &["the lab's depth inspector"]),
    ("car_fx.wgsl", &["a driven car's marks, smoke, dust, sparks and glass"]),
    // parts left out of the lab
    ("sky_cloud_noise.wgsl", &["the clouds' noise volumes"]),
    ("sky_fx.wgsl", &["the lamps' sprites, glare, glitter and rain"]),
    ("occlusion_hzb.wgsl", &["the depth pyramid"]),
    ("rigid_vegetation/assembly/voxel/hit.wgsl", &["posed voxel attributes"]),
    ("rigid_vegetation/assembly/skin.wgsl", &["rigid fig skinning"]),
    ("rigid_vegetation/draw.wgsl", &["rigid fig drawing, shadow and velocity"]),
    ("cluster_geometry/nanite_pages/lod.wgsl", &["static cluster LOD selection"]),
    ("cluster_geometry/nanite_pages/triangles.wgsl", &["static cluster index decoding"]),
    ("cluster_geometry/nanite_pages/positions.wgsl", &["static cluster position decoding"]),
    ("cluster_geometry/nanite_pages/streaming.wgsl", &["static cluster page priority"]),
    ("cluster_geometry/nanite_pages/bvh.wgsl", &["static cluster hierarchy decoding"]),
    ("cluster_geometry/nanite_pages/traverse.wgsl", &["static cluster hierarchy traversal"]),
    ("cluster_geometry/brick/ray.wgsl", &["Nanite checked brick hit"]),
    ("cluster_geometry/nanite_pages/brick_raster.wgsl", &["Nanite voxel intersection"]),
    ("cluster_geometry/nanite_pages/materials.wgsl", &["Nanite triangle material decode"]),
    ("cluster_draw/raster/ownership.wgsl", &["Nanite visible pixel ownership"]),
    ("cluster_draw/raster/material.wgsl", &["Nanite scene material lookup"]),
    ("cluster_geometry/nanite_pages/visibility.wgsl", &["opaque Nanite visibility"]),
    ("cluster_geometry/nanite_pages/hardware.wgsl", &["opaque Nanite raster"]),
    ("cluster_geometry/nanite_pages/resolve.wgsl", &["Nanite material identity and depth"]),
    ("cluster_draw/visibility_args.wgsl", &["opaque Nanite indirect draws"]),
    ("cluster_draw/raster/shading.wgsl", &["Nanite opaque material submission"]),
    ("cluster_draw/brick/point.wgsl", &["selected brick camera, sun and velocity"]),
    ("cluster_draw/brick/raster.wgsl", &["Nanite brick traversal and surface resolve"]),
    ("cluster_draw/brick/trace.wgsl", &["posed fig ray geometry and surface inputs"]),
    ("cluster_draw.wgsl", &["the city and regional cluster draws"]),
    ("city_bins.wgsl", &["the city drawn by material (`--city-bins`)"]),
    ("city_bins/draw.wgsl", &["the city drawn by material (`--city-bins`)"]),
    ("city_bins/old_light.wgsl", &["the near city without the replaced light (`--drop-replaced-light`)"]),
    ("glass_runs.wgsl", &["the glass drawn by material (`--glass-by-material`)"]),
    ("cluster_draw/regional.wgsl", &["the regional cluster draw"]),
    ("cluster_draw/regional_runs.wgsl", &["the regional indexed draw spans"]),
    ("dof.wgsl", &["depth of field"]),
    ("motion_blur.wgsl", &["motion blur"]),
    ("wheel_blur.wgsl", &["motion blur"]),
    ("cmaa2.wgsl", &["CMAA2 anti-aliasing"]),
    ("metalfx_prep.wgsl", &["the MetalFX prep"]),
    ("lit_fog.wgsl", &["the lit fog"]),
    ("lumen_haze.wgsl", &["the lit fog"]),
    ("lumen_haze/beams.wgsl", &["the lit fog"]),
    ("look_meter.wgsl", &["the scene meter"]),
    ("preview_model.wgsl", &["the model preview"]),
    ("people_hero_common.wgsl", STRANDS),
    ("people_hero_collection.wgsl", STRANDS),
    ("people_hero_strands.wgsl", STRANDS),
    ("ocean_life/fish.wgsl", &["the fish"]),
    ("ocean_life/fish_light.wgsl", &["the fish"]),
    ("ocean_life/reef_life.wgsl", &["the reef life"]),
    ("rt_path_trace.wgsl", &["the path tracer"]),
    ("rt_contact.wgsl", &["the traced contact shadows"]),
];

const PAGED_LAWN: &[&str] = &["the paged lawn shadow and velocity passes"];
const REGION: &[&str] = &["the regional surface renderer"];
const STRANDS: &[&str] = &["the hero people's strand hair (`--strand-hair`)"];
const LUMEN_CARDS: &str = "the Lumen surface cache and radiosity";
const COMMON: &[&str] = &["the hero people's strand hair", "motion blur", "the lit fog", "the MetalFX prep", "the model preview", LUMEN_CARDS];
const SKY_COMMON: &[&str] = &["the hero people's strand hair", "motion blur", "the lit fog", "the MetalFX prep", "the model preview", "depth of field", "the lamps' sprites, glare, glitter and rain"];
const CITY: &[&str] = &["the model preview"];

/// .wgsl files read only by pipelines the lab builds again, but by parts or under switches
/// the test scenes (tests/lab_rebuild.rs) do not have: agents, far trees, rocks, lawns, the far
/// layer, ocean life, far shore, decals, lamp shadows, the cinematic look, traced extras.
pub const REBUILT_ELSEWHERE: &[&str] = &[
    "mirrored_windows.wgsl",
    "whole_panes.wgsl",
    "agents_car_paint.wgsl",
    "agents_dents.wgsl",
    "agents_marks.wgsl",
    "car_age.wgsl",
    "car_decals.wgsl",
    "car_wear.wgsl",
    "agents_draw.wgsl",
    "agents_cull.wgsl",
    "agents_shadow.wgsl",
    "agents_contact.wgsl",
    "agents_rt.wgsl",
    "agents_rt_maps.wgsl",
    "agents_rt_common.wgsl",
    "agents_rt_probe.wgsl",
    "rt_mirror.wgsl",
    "people_contact.wgsl",
    "people_contact_depth.wgsl",
    "people_capsules.wgsl",
    "wardrobe.wgsl",
    "sky_velocity.wgsl",
    "hlod_trees.wgsl",
    "hlod_trees_list.wgsl",
    "hlod_trees_cull.wgsl",
    "tree_impostors.wgsl",
    "tree_impostors_common.wgsl",
    "tree_impostors_shadow.wgsl",
    "hlod_cull.wgsl",
    "hlod_draw.wgsl",
    "groundcover/rock_types.wgsl",
    "groundcover/rock_cull.wgsl",
    "groundcover/rock_draw.wgsl",
    "groundcover/rock_shadow.wgsl",
    "lawn_blades_cull.wgsl",
    "lawn_blades_sward_cull.wgsl",
    "turf_sward.wgsl",
    "terrain_cover.wgsl",
    "mesh_decals.wgsl",
    "ocean_life/habitat.wgsl",
    "ocean_life/kelp_blade.wgsl",
    "ocean_life/kelp_forest.wgsl",
    "ocean_life/materials.wgsl",
    "ocean_life/canopy.wgsl",
    "light_shadow.wgsl",
    "light_shadow_draw.wgsl",
    "light_shadow_props.wgsl",
    "light_shadow_agents.wgsl",
    "look_cine.wgsl",
    "look_cine_camera.wgsl",
    "look_cine_flare.wgsl",
    "look_cine_anamorphic.wgsl",
    "look_cine_adapt_glare.wgsl",
    "cine_camera.wgsl",
    "cine_shadow.wgsl",
    "anamorphic.wgsl",
    "scene_response.wgsl",
    "hyper_tonemap.wgsl",
    "look_photo.wgsl",
    "night_sky.wgsl",
    "props_leaf_pbr.wgsl",
    "props_leaf_vein.wgsl",
    "props_leaf_shapes.wgsl",
    "props_leaf_relief.wgsl",
    "props_leaf_lit.wgsl",
    "props_leaf_glint.wgsl",
    "props_room_light.wgsl",
    "leaf_light.wgsl",
    "tree_size.wgsl",
    "props_leaf_fall.wgsl",
    "props_yards.wgsl",
    "props_offsets_large.wgsl",
    "yards.wgsl",
    "pane_weather.wgsl", // under `--pane-weather`
    "pbr_glass.wgsl",
    "gltf_uv_pair.wgsl",
    "look_shadow_mask.wgsl",
    "gltf_maps.wgsl",
    "gi_visible_bilinear.wgsl",
    "surf.wgsl",
    "water_velocity.wgsl",
    "lumen/probe_trace.wgsl", // optional screen probes require launch-time resources
    "lumen/probe_cull.wgsl",
    "lumen/probe_filter.wgsl",
    "lumen/aim.wgsl",
    "rt_scene/waves.wgsl",
    "lumen/fallback_list.wgsl",
    "lumen/fallback_waves.wgsl",
    "lumen/hit_cache.wgsl",
    "lumen/wave_rays.wgsl",
    "lumen/probe_waves.wgsl",
    "lumen/adaptive.wgsl",
    "lumen/integrate.wgsl",
    "lumen/isolated.wgsl", // guarded receiver gathers
    "virtual_texture/instance_feedback.wgsl", // prop and agent instance feedback
    "virtual_texture/specialization/batch.wgsl", // the street feedback experiment
    "lumen/probe_rest.wgsl",
    "lumen/probe_visibility.wgsl",
    "lumen/support.wgsl",
    "lumen/radiance_update.wgsl",
    "lumen/radiance_visibility.wgsl",
    "lumen/radiance_resolve.wgsl",
    "lumen/screen_trace.wgsl",
    "lumen/screen_visibility.wgsl",
    "lumen/history_support.wgsl",
    "lumen/reflection.wgsl",
    "lumen/reflection_math.wgsl",
    "lumen/reflection_weight.wgsl",
    "lumen/reflection_thin.wgsl",
    "rt_reflect/hit_cache.wgsl",
    "rt_reflect/waves.wgsl",
    "rt_shadow.wgsl",
    "rt_restir_di.wgsl",
    "restir_di.wgsl",
    "restir_di/penumbra.wgsl",
    "cache_visibility.wgsl",
    // the hero people (`--npc-hero`), their probe; the hybrid rooms; the far shadow map, the
    // landmarks' wires and the far lamps (attached with the far layer); the probe grid's sky
    // (`--probe-sky`); the velocity passes (made on the first moving frame)
    "people_hero_skin.wgsl",
    "people_hero_hair.wgsl",
    "people_hero_inset.wgsl",
    "people_hero_eye.wgsl",
    "people_hero_fur.wgsl",
    "people_hero_ssss.wgsl",
    "people_hero_ground_bounce.wgsl",
    "people_hero_velocity.wgsl",
    "people_hero_probe.wgsl",
    "people_skin_morph.wgsl",
    "hybrid_rooms_draw.wgsl",
    "hybrid_rooms_cull.wgsl",
    "window_habits.wgsl",
    "window_identity.wgsl",
    "far_shadow_cull.wgsl",
    "far_shadow_albedo.wgsl",
    "hlod_far_shadow.wgsl",
    "landmarks_wire.wgsl",
    "hlod_lights.wgsl",
    "probe_sky.wgsl",
    "props_velocity.wgsl",
    "props_leaf_fall_velocity.wgsl",
    "lawn_blades_velocity.wgsl",
    "lawn_blades_sward_velocity.wgsl",
];

/// .wgsl files that never reach the frame.
pub const NEVER_IN_FRAME: &[&str] = &[];

/// The plain names of the parts of the frame that read `file` (relative to src/, as
/// "look_light.wgsl") and are not built again by `lab_city_build` or `lab_rebuild_traced`.
pub fn not_rebuilt(file: &str) -> Vec<&'static str> {
    NOT_REBUILT.iter().filter(|(f, _)| *f == file).flat_map(|(_, parts)| parts.iter().copied()).collect()
}

#[cfg(test)]
mod part_tests {
    /// Each part a job can leave out has a bit of its own, so a job's `pass_skip` names what it
    /// left out and no more.
    #[test]
    fn pass_skip_parts_share_no_bit() {
        let mut seen = 0u32;
        for bit in super::part::ALL {
            assert_eq!(bit.count_ones(), 1);
            assert_eq!(seen & bit, 0, "{bit}");
            seen |= bit;
        }
        assert_eq!(seen, (1 << super::part::ALL.len()) - 1);
    }
}
