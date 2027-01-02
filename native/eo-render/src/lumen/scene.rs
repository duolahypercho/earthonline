//! Native card registration for the submitted Earth ray scene.
//! This file owns the host interface. Source-derived sampling lives in WGSL.
#[path = "mesh_cards.rs"]
mod mesh_cards;
#[path = "scene_classes.rs"]
pub(crate) mod classes;
#[path = "scene_multiview.rs"]
pub(crate) mod multiview;
#[path = "scene_card_lamps.rs"]
mod card_lamps;
#[path = "scene_radio_sample.rs"]
mod radio_sample;
#[path = "scene_radiosity.rs"]
pub(crate) mod radiosity;
#[path = "scene_pages.rs"]
mod residency;
pub(crate) use residency::CardMask;
#[path = "scene_source.rs"]
pub(crate) mod source;

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

pub const LUMEN_SURFACE_CACHE_SWITCHES: [&str; 2] =
    ["--lumen-surface-cache", "--no-lumen-surface-cache"];

static EXPLICIT: AtomicU8 = AtomicU8::new(0);
thread_local! { static SCOPED: Cell<Option<bool>> = const { Cell::new(None) }; }

pub fn set_lumen_surface_cache(on: bool) {
    EXPLICIT.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

pub fn lumen_surface_cache_enabled() -> bool {
    SCOPED
        .with(Cell::get)
        .unwrap_or_else(|| match EXPLICIT.load(Ordering::Relaxed) {
            2 => true,
            1 => false,
            _ => super::super::process_args()
                .iter()
                .rev()
                .find(|s| LUMEN_SURFACE_CACHE_SWITCHES.contains(&s.as_str()))
                .is_some_and(|s| s == LUMEN_SURFACE_CACHE_SWITCHES[0]),
        })
}

pub fn with_lumen_surface_cache<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SCOPED.with(|s| s.set(self.0));
        }
    }
    let _old = Restore(SCOPED.with(|s| s.replace(Some(on))));
    body()
}

use glam::Vec3;
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};

use crate::rt_scene::lumen_evidence::{far, groom, probe, projected};
pub(crate) const BINDING: u32 = 21;
// Preserve all 156 established counter offsets and the aligned header.
pub(crate) const MODEL_START: usize = far::START + far::WORDS;
const _: () = assert!(MODEL_START == 156 && SLOTS == 8192 && crate::rt_scene::STATIC_MODEL_MAX_GEOMS <= 256);
const _: () = assert!(crate::rt_match::SKIN_SLOTS == 32 && crate::rt_scene::DYN_GEO_WORDS == 4);
// The optional observer follows zero or one whole visibility bank.
const _: () = assert!(residency::BYTES % (128 * 4) == 0);
pub(crate) const COUNTER_BYTES: u64 = ((MODEL_START + 4) * 4) as u64;
const SIDES: u32 = 6;
// UE 5.9 LumenSceneRendering.cpp:108 uses 300 captures per update.
// Reserve one page per signed direction and assign the remaining pages
// to the highest-coverage interior clusters. Static projections retain their first intersections.
const PAGES: u32 = 300;
const MESHES: u32 = PAGES / SIDES;
const RES: u32 = 16;
const SLOTS: u32 = crate::rt_scene::MAX_INSTANCES;
const HEADER_WORDS: u32 = 4 + SLOTS + MESHES * 12 + PAGES * 9;
const TEXEL_BYTES: u64 = 64;
const BYTES: u64 =
    COUNTER_BYTES + (HEADER_WORDS as u64) * 4 + (MESHES * SIDES * RES * RES) as u64 * TEXEL_BYTES;

// Compare the compiled gather interface with the host allocation. It may
// only address the observed tail after all live texels and lighting history.
#[cfg(test)]
pub(crate) fn assert_corner_layout(source: &str, radio: bool) {
    use wgpu::naga;
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    let (_, atlas) = module.global_variables.iter().find(|(_, var)| {
        var.binding.is_some_and(|b| b.group == 0 && b.binding == BINDING)
    }).unwrap();
    let naga::TypeInner::Struct { members, .. } = &module.types[atlas.ty].inner else {
        panic!("card atlas must be a storage struct");
    };
    let tail = members.last().unwrap();
    let start = BYTES + if radio { radiosity::extra_bytes() } else { 0 };
    assert_eq!(u64::from(tail.offset), start);
    assert!(matches!(module.types[tail.ty].inner, naga::TypeInner::Array {
        size: naga::ArraySize::Dynamic, stride: 4, ..
    }));
}

fn directional_weights(accepted: u32, counters: [u32; 16]) -> serde_json::Value {
    let total = |index| {
        let bits = u64::from(counters[index]) | (u64::from(counters[index + 1]) << 32);
        bits as f64 / 65536.
    };
    let cache = total(6usize);
    let partial = counters[5];
    json!({
        "full":accepted-partial,"partial":partial,
        "cache_sum":cache,"hardware_residual_sum":f64::from(accepted)-cache,
        "positive_cache_red":counters[8],"out_of_range":counters[9],
        "q16_low_high":{"cache_sum":&counters[6..8],"cache_y":&counters[10..12],
            "hardware_residual_y":&counters[12..14],"hardware_before_y":&counters[14..16]},
        "cache_y":total(10),"hardware_residual_y":total(12),"hardware_before_y":total(14),
        "uncovered_taps":{"unallocated":counters[2],"backface":counters[3],"clearance":counters[4]},
        "scope":"Accepted directions before importance and clipping, sums of linear luminance and trilinear weight at 1/65536 resolution. Out-of-range terms omitted. Uncovered taps count visits, including attempts later vetoed."
    })
}

#[cfg(test)]
#[test]
fn lumen_radiance_cache_measures_coverage_and_hardware_residual_across_wrap() {
    let mut counts = [0u32; 16];
    counts[5] = 1;
    counts[6] = 16384;
    counts[7] = 1;
    counts[10] = 1;
    counts[11] = 2;
    counts[12] = 32768;
    counts[14] = 65536;
    let w = directional_weights(65537, counts);
    assert_eq!(w["cache_sum"], 65536.25);
    assert_eq!(w["hardware_residual_sum"], 0.75);
    assert_eq!(w["cache_y"], 131072. + 1. / 65536.);
    assert_eq!(w["hardware_residual_y"], 0.5);
    assert_eq!(w["hardware_before_y"], 1.);
    assert_eq!(w["partial"], 1);
    assert_eq!(w["full"], 65536);
}

#[cfg(test)]
#[test]
fn lumen_radiance_cache_q16_split_totals_at_1080p_and_4k() {
    // Any interleaving of low-word atomic additions has a total order.
    // Each carry belongs to exactly one prior value. Delaying every high
    // update until after every low update cannot change the final sum.
    // Compare with independent u64 products, including at full occupancy
    // of both half-rate receiver and probe passes.
    for samples in [960 * 540u32, 1920 * 1080, 2 * 1920 * 1080] {
        let mut raw = [0u32; 16];
        raw[5] = samples;
        // 0.13 weight, 0.13 Y, 0.87 Y and the largest admitted Y.
        let terms = [
            (6usize, 8520u32),
            (10, 8520),
            (12, 57016),
            (14, 65535 * 65536),
        ];
        for (i, q) in terms {
            let mut carries = 0u32;
            for _ in 0..samples {
                let old = raw[i];
                raw[i] = old.wrapping_add(q);
                carries += u32::from(old > u32::MAX - q);
            }
            raw[i + 1] = carries;
        }
        let report = directional_weights(samples, raw);
        for ((i, q), name) in terms.into_iter().zip([
            "cache_sum",
            "cache_y",
            "hardware_residual_y",
            "hardware_before_y",
        ]) {
            let expected = u64::from(samples) * u64::from(q);
            assert!(expected > u64::from(u32::MAX));
            let pair = &report["q16_low_high"][name];
            assert_eq!(
                pair[0].as_u64().unwrap() | (pair[1].as_u64().unwrap() << 32),
                expected
            );
            assert_eq!(report[name].as_f64().unwrap(), expected as f64 / 65536.);
            assert_eq!(raw[i + 1] as u64, expected >> 32);
        }
        assert_eq!(report["out_of_range"], 0);
        assert_eq!(
            report["cache_sum"].as_f64().unwrap()
                + report["hardware_residual_sum"].as_f64().unwrap(),
            f64::from(samples)
        );
    }
}

pub(crate) fn requested(features: crate::look::ShaderFeatures) -> bool {
    features.rt_gi && !features.path_trace && lumen_surface_cache_enabled()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Owner {
    Static(crate::rt_scene::RtKey),
    Rigid {
        kind: u32,
        model: u32,
        card_actor: Option<crate::agents::CardActor>,
        /// CPU evidence only. Three row-major rows mapping local xyz1 to world xyz.
        rigid_transform: Option<[f32; 12]>,
    },
    Skinned {
        model: u32,
        /// Per-upload index for pose lookup, never a stable actor identity.
        actor: u32,
        card_actor: Option<crate::agents::CardActor>,
    },
    Blades { rows: [u32; 2], generation: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Instance {
    /// Index in this exact TLAS build, never persisted across builds.
    pub slot: u32,
    pub custom: u32,
    pub min: Vec3,
    pub max: Vec3,
    pub owner: Owner,
}

impl Instance {
    fn supported(&self) -> bool {
        self.slot < SLOTS
            && self.min.is_finite()
            && self.max.is_finite()
            && self.min.cmple(self.max).all()
            && (self.max - self.min).max_element() > 0.
            && !matches!(self.owner, Owner::Blades { rows, .. }
                if rows[0] == rows[1] || self.custom & (crate::rt_scene::RT_DYN_BIT | crate::rt_scene::RT_LEAF_BIT)
                    != crate::rt_scene::RT_DYN_BIT)
            && !matches!(
                self.owner,
                Owner::Rigid {
                    kind: crate::rt_scene::RT_DYN_KIND_PERSON,
                    ..
                }
            )
    }

    fn identity(&self) -> Value {
        use crate::agents::CardActor;
        let (source, actor, transform) = match self.owner {
            Owner::Static(key) => (json!({"rt_key":format!("{key:?}")}), None, None),
            Owner::Rigid { kind, model, card_actor, rigid_transform } =>
                (json!({"rigid_kind":kind,"model":model}), card_actor, rigid_transform),
            Owner::Skinned { model, actor, card_actor } =>
                (json!({"skinned_actor":actor,"model":model}), card_actor, None),
            Owner::Blades { rows, generation } =>
                (json!({"grove_rows":rows,"source_generation":generation}), None, None),
        };
        let actor = actor.map(|actor| match actor {
            CardActor::Vehicle(id) => json!({"kind":"vehicle","id":id}),
            CardActor::Walker(id) => json!({"kind":"walker","id":id}),
        });
        json!({"slot":self.slot,"custom":self.custom,"source":source,
            "actor":actor,"rigid_transform":transform,
            "bounds_m":[self.min.to_array(),self.max.to_array()]})
    }
}

#[derive(Default)]
struct Resident {
    /// Contains exactly the supported candidates from the current TLAS. The
    /// nearest MESHES are a slot-ordered prefix, including when the camera
    /// moves without any TLAS rebuild.
    candidates: Vec<Instance>,
    visibility: residency::History,
    controls: radio_sample::Controls,
    focus: source::focus::Focus,
    multiview: Option<multiview::Pass>,
    plans: std::collections::BTreeMap<crate::rt_scene::RtKey, Arc<source::Plan>>,
    pages: u32,
    clustered: u32,
    omitted: u32,
    eye: Vec3,
    submitted: u32,
    moving: u32,
    skin: u32,
    leaves: u32,
    meshes: u32,
    rigid: u32,
    rigid_candidates: u32,
    skinned: u32,
    skinned_candidates: u32,
    skinned_submitted: u32,
    blade_candidates: u32,
    blades: u32,
    posed_people: u32,
    generation: u32,
    invalidations: u64,
    // The first actual dispatch since allocation or explicit retirement.
    first_capture: Option<(u64, u32, u32)>,
    pending: bool,
    frames: u64,
    observed: bool,
    ready: bool,
}

fn select(eye: Vec3, objects: &mut [Instance]) -> &[Instance] {
    let dist = |v: &Instance| eye.distance_squared(eye.clamp(v.min, v.max));
    let cmp = |a: &Instance, b: &Instance| {
        dist(a)
            .total_cmp(&dist(b))
            .then_with(|| a.slot.cmp(&b.slot))
    };
    let count = objects.len().min(MESHES as usize);
    if count < objects.len() {
        objects.select_nth_unstable_by(count, cmp);
    }
    objects[..count].sort_unstable_by_key(|v| v.slot);
    &objects[..count]
}

impl Resident {
    fn register_candidates(&mut self, objects: impl Iterator<Item = Instance>) {
        self.candidates.clear();
        self.rigid_candidates = 0;
        self.skinned_candidates = 0;
        self.skinned_submitted = 0;
        self.skinned = 0;
        self.posed_people = 0;
        self.blade_candidates = 0;
        self.blades = 0;
        for instance in objects {
            let skin = u32::from(matches!(instance.owner, Owner::Skinned { .. }));
            self.skinned_submitted += skin;
            if instance.supported() {
                self.skinned_candidates += skin;
                self.blade_candidates += u32::from(matches!(instance.owner, Owner::Blades { .. }));
                self.rigid_candidates += u32::from(matches!(instance.owner, Owner::Rigid { .. }));
                self.candidates.push(instance);
            } else if matches!(
                instance.owner,
                Owner::Rigid {
                    kind: crate::rt_scene::RT_DYN_KIND_PERSON,
                    ..
                }
            ) {
                self.posed_people += 1;
            }
        }
    }

    // Registration is per TLAS instance. Material or primitive rejection
    // after capture is counted separately in the GPU lookup counters.
    fn registration(&self) -> Value {
        let class = |submitted: u32, admitted: u32| json!({"submitted":submitted, "admitted":admitted, "fallback":submitted-admitted});
        let eligible = self.candidates.len() as u32;
        let other = self.submitted
            - eligible
            - (self.skin - self.skinned_candidates - self.blade_candidates)
            - self.leaves
            - self.posed_people;
        json!({
            "static":class(eligible - self.rigid_candidates - self.skinned_candidates - self.blade_candidates,
                self.meshes - self.rigid - self.skinned - self.blades),
            "skinned":class(self.skinned_submitted, self.skinned),
            "rigid":class(self.rigid_candidates, self.rigid),
            "posed_people":class(self.posed_people, 0),
            "skinned_figures_and_groves":class(self.skin - self.skinned_submitted - self.blade_candidates, 0),
            "leaf":class(self.leaves + self.blade_candidates, self.blades),
            "other_or_invalid":class(other, 0),
        })
    }

    fn invalidate(&mut self) -> bool {
        if self.pending || self.submitted == 0 {
            return false;
        }
        self.pending = true;
        self.invalidations += 1;
        self.first_capture = None;
        crate::cache_log::note("surface_cache", "invalidated", self.pages as u64);
        self.visibility.invalidate();
        if let Some(p) = &mut self.multiview {
            p.reset();
        }
        self.candidates.clear();
        self.submitted = 0;
        self.moving = 0;
        self.meshes = 0;
        self.pages = 0;
        self.clustered = 0;
        self.omitted = 0;
        self.rigid = 0;
        self.rigid_candidates = 0;
        self.skinned_candidates = 0;
        self.skinned_submitted = 0;
        self.skinned = 0;
        self.posed_people = 0;
        self.skin = 0;
        self.leaves = 0;
        self.blade_candidates = 0;
        self.blades = 0;
        self.observed = false;
        self.ready = false;
        true
    }
    fn directory(&mut self, eye: Vec3) -> Vec<u32> {
        self.eye = eye;
        self.generation = self.generation.wrapping_add(1);
        let meshes = select(eye, &mut self.candidates);
        self.meshes = meshes.len() as u32;
        self.skinned = meshes
            .iter()
            .filter(|o| matches!(o.owner, Owner::Skinned { .. }))
            .count() as u32;
        self.blades = meshes
            .iter()
            .filter(|o| matches!(o.owner, Owner::Blades { .. }))
            .count() as u32;
        self.rigid = meshes
            .iter()
            .filter(|o| matches!(o.owner, Owner::Rigid { .. }))
            .count() as u32;
        self.ready = false;
        self.observed = false;
        // A new TLAS can reuse an old slot. No reader may see its pages
        // until a complete capture is ordered before the consuming pass.
        let mut words = directory(meshes, self.generation);
        (self.pages, self.clustered, self.omitted) = pages(meshes, &self.plans, &mut words);
        self.visibility.place(meshes, self.pages, &mut words);
        if let Some(p) = &mut self.multiview {
            if crate::rt_scene::lumen_evidence::enabled() {
                p.tag_models(&self.candidates, &mut words);
            }
            if self.visibility.persistent != 0 && !self.controls.trace_only {
                p.prepare(&self.candidates, self.meshes, self.pages, &words);
            } else {
                p.reset();
            }
        }
        words[0] = 0;
        words
    }

    fn camera_changed_selection(&mut self, eye: Vec3) -> bool {
        if self.eye == eye || self.candidates.len() <= MESHES as usize {
            return false;
        }
        self.eye = eye;
        let slots: [u32; MESHES as usize] = std::array::from_fn(|i| self.candidates[i].slot);
        select(eye, &mut self.candidates)
            .iter()
            .zip(slots)
            .any(|(v, old)| v.slot != old)
    }
}

fn directory(meshes: &[Instance], generation: u32) -> Vec<u32> {
    let mut data = vec![0; HEADER_WORDS as usize];
    data[0] = meshes.len() as u32;
    data[2] = generation;
    data[3] = (crate::rt_gi::RtGiConfig::default().reach_m * 2.).to_bits();
    for (i, m) in meshes.iter().enumerate() {
        let slot = 4 + m.slot as usize;
        assert_eq!(data[slot], 0, "two owners for one ray instance");
        data[slot] = i as u32 + 1;
        let at = 4 + SLOTS as usize + 12 * i;
        let center = (m.max + m.min) * 0.5;
        // Planar meshes keep their real center. Give the orthographic
        // projection a near and far plane on either side of the surface.
        let extent = ((m.max - m.min) * 0.5).max(Vec3::splat(0.01));
        data[at..at + 3].copy_from_slice(&center.to_array().map(f32::to_bits));
        if let Owner::Skinned { actor, .. } = m.owner {
            // A nonzero actor tag ties a posed span to this exact upload.
            data[at + 3] = (actor as f32 + 1.).to_bits();
        }
        data[at + 4..at + 7].copy_from_slice(&extent.to_array().map(f32::to_bits));
        let (kind, model) = match m.owner {
            Owner::Static(_) => (0, 0),
            Owner::Rigid { kind, model, .. } => (kind, model),
            Owner::Skinned { model, .. } => (crate::rt_scene::RT_DYN_KIND_PERSON, model),
            // LC_GROVE_BLADES is moving and restricted to tagged blades, even
            // when the same scene BLAS also contains the trunk.
            Owner::Blades { rows, .. } => (u32::MAX, rows[1]),
        };
        data[at + 8..at + 12].copy_from_slice(&[m.slot + 1, m.custom, kind, model]);
    }
    data
}

// Each owner has a list of pages for each of its signed projections.
// Unrepresented directions keep the outer projection. Interior pages draw
// only from the remainder of the global page allowance, in score order.
fn pages(
    meshes: &[Instance],
    plans: &std::collections::BTreeMap<crate::rt_scene::RtKey, Arc<source::Plan>>,
    data: &mut [u32],
) -> (u32, u32, u32) {
    use mesh_cards::Card;
    let heads = (4 + SLOTS + MESHES * 12) as usize;
    let atlas = heads + PAGES as usize;
    let mut active = Vec::new();
    let mut extras = Vec::new();
    let mut cooked = 0;
    for (i, m) in meshes.iter().enumerate() {
        let cards = match m.owner {
            Owner::Static(k) => plans.get(&k).map_or(&[][..], |p| p.cards.as_slice()),
            _ => &[],
        };
        for face in 0..SIDES {
            let mut matching = cards.iter().filter(|c| c.face == face);
            if let Some(card) = matching.next() {
                active.push((i, *card));
                cooked += 1;
                extras.extend(matching.map(|c| (i, *c)));
            } else {
                active.push((
                    i,
                    Card {
                        center: (m.min + m.max) * 0.5,
                        extent: ((m.max - m.min) * 0.5).max(Vec3::splat(0.01)),
                        face,
                        score: 0.,
                        near: 0,
                    },
                ));
            }
        }
    }
    extras.sort_by(|a, b| b.1.score.total_cmp(&a.1.score));
    let admitted = extras.len().min(PAGES as usize - active.len());
    let dropped = extras.len() - admitted;
    active.extend(extras.into_iter().take(admitted));
    for (p, (mesh, card)) in active.iter().enumerate() {
        let index = heads + mesh * SIDES as usize + card.face as usize;
        let addr = atlas + 8 * p;
        data[addr..addr + 3].copy_from_slice(&card.center.to_array().map(f32::to_bits));
        data[addr + 3] = *mesh as u32 | card.face << 16;
        data[addr + 4..addr + 7].copy_from_slice(&card.extent.to_array().map(f32::to_bits));
        data[addr + 7] = data[index];
        data[index] = p as u32 + 1;
    }
    (
        active.len() as u32,
        cooked + admitted as u32,
        dropped as u32,
    )
}

// Only immutable kernels follow the parked renderer into a new tangent frame.
struct Pipelines {
    capture: wgpu::ComputePipeline,
    native_cache: bool,
    visibility: bool,
    evidence_tail_bytes: u64,
    radiosity: Option<radiosity::Pipelines>,
}

pub(crate) struct SurfaceCache {
    // Scene addresses, TLAS slots and local keys can all recur on a later
    // cut. This identifier belongs to the allocation, not its pipelines.
    atlas: u64,
    pipelines: Arc<Pipelines>,
    regional: bool,
    budget: Arc<source::Budget>,
    buffer: wgpu::Buffer,
    state: Mutex<Resident>,
}
impl SurfaceCache {
    pub(crate) fn layout_entry() -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding: BINDING,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }
    pub(crate) fn binding(&self) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding: BINDING,
            resource: self.buffer.as_entire_binding(),
        }
    }
    pub(crate) fn new(d: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> Self {
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Lumen card capture"),
            source: wgpu::ShaderSource::Wgsl(capture_source().into()),
        });
        let pipeline_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Lumen card capture"),
            bind_group_layouts: &[Some(layout)],
            immediate_size: 0,
        });
        let capture = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Lumen card capture"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("lc_capture"),
            compilation_options: Default::default(),
            cache: None,
        });
        let pipelines = Arc::new(Pipelines {
            capture,
            native_cache: crate::radiance_cache::native::active(),
            visibility: residency::supported(),
            evidence_tail_bytes: classes::bytes() + probe::trace::tail_bytes(),
            radiosity: radiosity::lumen_radiosity_enabled()
                .then(|| radiosity::Pipelines::new(d, &pipeline_layout)),
        });
        Self::allocate(d, pipelines, None)
    }

    pub(crate) fn for_region(&self, d: &wgpu::Device, plans: &source::RegionalPlans) -> Self {
        Self::allocate(d, self.pipelines.clone(), Some(plans))
    }

    fn allocate(
        d: &wgpu::Device,
        pipelines: Arc<Pipelines>,
        plans: Option<&source::RegionalPlans>,
    ) -> Self {
        let buffer = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Lumen card pages"),
            size: BYTES
                + pipelines.evidence_tail_bytes
                + if pipelines.visibility {
                    residency::BYTES
                } else {
                    0
                }
                + if pipelines.radiosity.is_some() {
                    radiosity::extra_bytes()
                } else {
                    0
                },
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        static NEXT_ATLAS: AtomicU64 = AtomicU64::new(1);
        Self {
            atlas: NEXT_ATLAS
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
                .expect("Lumen atlas identity exhausted"),
            pipelines,
            regional: plans.is_some(),
            budget: plans
                .and_then(source::RegionalPlans::budget)
                .unwrap_or_default(),
            buffer,
            state: Mutex::new(Resident::default()),
        }
    }
    pub(crate) fn radiosity_active(&self) -> bool {
        self.pipelines.radiosity.is_some()
    }
    pub(crate) fn prepare(
        &self,
        key: crate::rt_scene::RtKey,
        geoms: &[crate::rt_scene::RtGeom],
        min: Vec3,
        max: Vec3,
        source: source::Source<'_>,
    ) -> Option<Box<source::Plan>> {
        if self.regional {
            return None;
        }
        source.plan(Some(&self.budget), key, geoms, min, max)
    }
    pub(crate) fn register(
        &self,
        queue: &wgpu::Queue,
        key: crate::rt_scene::RtKey,
        prepared: Option<Arc<source::Plan>>,
        mask: CardMask,
    ) {
        let mut state = self.state.lock().unwrap();
        state.focus.revoke(key);
        state.visibility.register_mask(key, mask);
        // Different cuts may reuse the same key, offsets and local bounds.
        // A foreign reservation can never supply pages to this generation.
        if let Some(plan) = prepared.filter(|p| p.belongs_to(&self.budget)) {
            state.plans.insert(key, plan);
        } else {
            state.plans.remove(&key);
        }
        // Replacing a submitted source can reuse the same slot and custom
        // ID. Do not expose the old projection to any subsequent read.
        if state
            .candidates
            .iter()
            .any(|i| matches!(i.owner,Owner::Static(k) if k==key))
            && state.invalidate()
        {
            queue.write_buffer(
                &self.buffer,
                COUNTER_BYTES,
                bytemuck::cast_slice(&[0u32; 2]),
            );
        }
    }
    pub(crate) fn bytes(&self) -> u64 {
        self.buffer.size()
    }
    pub(crate) fn register_multiview(
        &mut self,
        d: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        buffers: [&wgpu::Buffer; 3],
        sources: std::collections::BTreeMap<crate::rt_scene::RtKey, multiview::Source>,
    ) {
        self.state.get_mut().unwrap().multiview =
            Some(multiview::Pass::new(d, layout, buffers, sources));
    }

    pub(crate) fn register_model_views(&self, key: crate::rt_scene::RtKey, source: multiview::Source) {
        if let Some(p) = &mut self.state.lock().unwrap().multiview {
            p.publish(key, source);
        }
    }

    // Resolve only during synchronous capture. An asynchronous inspector
    // may run after the same TLAS slot or object key has been replaced.
    pub(crate) fn model_witness(&self, packed: u32) -> Option<Value> {
        let state = self.state.lock().unwrap();
        state.multiview.as_ref()?.witness(&state.candidates, packed)
    }

    pub(crate) fn retire_multiview(&self, key: crate::rt_scene::RtKey) {
        if let Some(p) = &mut self.state.lock().unwrap().multiview {
            p.retire(key);
        }
    }

    pub(crate) fn stores_visibility(&self) -> bool {
        self.pipelines.visibility
    }
    pub(crate) fn sync(
        &self,
        queue: &wgpu::Queue,
        eye: Vec3,
        submitted: usize,
        skin: usize,
        leaves: usize,
        statics: usize,
        moving: usize,
        static_meshes: impl Iterator<Item = (Instance, Option<&'static str>)>,
        moving_meshes: impl Iterator<Item = Instance>,
    ) {
        let mut s = self.state.lock().unwrap();
        // A live override can toggle transform origins or disable refits
        // between writes. The ordinary game instead supplies per-source
        // evidence from the same movement index used to build this TLAS.
        let mut veto = crate::lab::enabled().then_some("live transform or motion override");
        s.register_candidates(static_meshes.map(|(instance, blocker)| {
            veto = veto.or(blocker);
            instance
        }).chain(moving_meshes));
        let Resident {
            visibility,
            candidates,
            ..
        } = &mut *s;
        // Selection reorders the directory. Check the original TLAS prefix
        // first, so even a single missing static blocker disables reuse.
        let prefix = candidates.partition_point(|i| matches!(i.owner, Owner::Static(_)));
        visibility.sync(&candidates[..prefix], statics, self.pipelines.visibility && veto.is_none());
        if veto.is_some() {
            visibility.fallback = veto;
        }
        s.submitted = submitted as u32;
        s.moving = moving as u32;
        s.pending = false;
        s.skin = skin as u32;
        s.leaves = leaves as u32;
        queue.write_buffer(
            &self.buffer,
            COUNTER_BYTES,
            bytemuck::cast_slice(&s.directory(eye)),
        );
    }

    pub(crate) fn invalidate(&self, queue: &wgpu::Queue) {
        let mut state = self.state.lock().unwrap();
        state.focus.invalidate();
        if state.invalidate() {
            queue.write_buffer(
                &self.buffer,
                COUNTER_BYTES,
                bytemuck::cast_slice(&[0u32; 2]),
            );
        }
    }
    pub(crate) fn awaiting_sync(&self) -> bool {
        self.state.lock().unwrap().pending
    }
    pub(crate) fn update_camera(&self, queue: &wgpu::Queue, eye: Vec3) {
        let mut s = self.state.lock().unwrap();
        if s.camera_changed_selection(eye) {
            queue.write_buffer(
                &self.buffer,
                COUNTER_BYTES,
                bytemuck::cast_slice(&s.directory(eye)),
            );
        }
    }

    pub(crate) fn encode(
        &self,
        enc: &mut wgpu::CommandEncoder,
        queue: &wgpu::Queue,
        scene: &wgpu::BindGroup,
        observe: bool,
        ts: crate::lighting::Ts<'_>,
    ) {
        let mut s = self.state.lock().unwrap();
        if s.meshes == 0 {
            s.observed = false;
            s.ready = false;
            return;
        }
        let (flags, filter_changed, reproject) = s.controls.update(self.radiosity_active());
        if reproject && s.multiview.is_some() {
            // A raster hit is never a valid observation of the first-hit control.
            // Keep all blockers and geometry registrations. Only projections change.
            let eye = s.eye;
            s.visibility.forget_projections();
            let directory = s.directory(eye);
            queue.write_buffer(&self.buffer, COUNTER_BYTES, bytemuck::cast_slice(&directory));
        }
        let new_generation = !s.ready;
        s.observed = observe;
        s.ready = true;
        let pages = s.pages;
        let mut visibility = s.visibility.capture(pages) | flags;
        if visibility & 3 != 0 && s.moving != 0 {
            visibility |= 4;
        }
        queue.write_buffer(
            &self.buffer,
            COUNTER_BYTES,
            bytemuck::cast_slice(&[s.meshes, u32::from(s.observed), visibility]),
        );
        if self.radiosity_active() {
            // Per-card comparisons span capture and ray tracing. Reset
            // them once, ordered before either producer in this encoder.
            enc.clear_buffer(
                &self.buffer,
                BYTES + radiosity::CHANGES_AT,
                Some(radiosity::CHANGE_BYTES),
            );
            let bank = s.frames as u32 & 1;
            let [phase, centered] = radiosity::jitter();
            queue.write_buffer(
                &self.buffer,
                BYTES,
                bytemuck::cast_slice(&[u32::from(new_generation) | s.visibility.indirect_veto() | (u32::from(filter_changed) << 4), bank, phase, centered]),
            );
        }
        if s.observed {
            enc.clear_buffer(&self.buffer, 0, Some(COUNTER_BYTES));
            if self.pipelines.evidence_tail_bytes > 0 {
                enc.clear_buffer(
                    &self.buffer,
                    self.buffer.size() - self.pipelines.evidence_tail_bytes,
                    None,
                );
            }
        }
        let multiview = if s.controls.trace_only {
            if let Some(view) = &mut s.multiview { view.reset(); }
            false
        } else {
            s.multiview.as_mut().is_some_and(|v| v.render(enc, queue))
        };
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Lumen orthographic surface capture and lighting"),
            timestamp_writes: crate::lighting::compute_writes(ts, crate::lighting::Q_LUMEN_CARDS),
        });
        if multiview {
            let view = s.multiview.as_ref().unwrap();
            pass.set_pipeline(&view.capture);
            pass.set_bind_group(1, &view.output, &[]);
        } else {
            pass.set_pipeline(&self.pipelines.capture);
        }
        pass.set_bind_group(0, scene, &[]);
        pass.dispatch_workgroups(RES.div_ceil(8), RES.div_ceil(8), s.pages);
        drop(pass);
        if let Some(radiosity) = &self.pipelines.radiosity {
            radiosity.encode(enc, scene, s.pages, ts);
        }
        s.frames += 1;
        if s.first_capture.is_none() {
            s.first_capture = Some((s.frames, s.visibility.reused, s.visibility.captured));
        }
    }
    pub(crate) fn copy_counts(
        &self,
        enc: &mut wgpu::CommandEncoder,
        out: &wgpu::Buffer,
        offset: u64,
    ) -> bool {
        if !self.state.lock().unwrap().observed {
            return false;
        }
        enc.copy_buffer_to_buffer(&self.buffer, 0, out, offset, COUNTER_BYTES);
        true
    }

    pub(crate) fn sample_bytes(&self) -> u64 {
        COUNTER_BYTES + self.pipelines.evidence_tail_bytes
    }

    pub(crate) fn copy_sample(&self, enc: &mut wgpu::CommandEncoder, out: &wgpu::Buffer) -> bool {
        if (out.size() != self.sample_bytes() && out.size() != self.shot_bytes())
            || !self.copy_counts(enc, out, 0) {
            return false;
        }
        self.copy_probes(enc, out);
        let extra = self.pipelines.evidence_tail_bytes;
        if extra != 0 {
            enc.copy_buffer_to_buffer(
                &self.buffer,
                self.buffer.size() - extra,
                out,
                COUNTER_BYTES,
                extra,
            );
        }
        true
    }

    pub(crate) fn frames(&self) -> u64 {
        self.state.lock().unwrap().frames
    }

    pub(crate) fn report(&self, bytes: Option<&[u8]>) -> Value {
        self.describe(bytes, true)
    }

    pub(crate) fn page_count(&self) -> u32 {
        self.state.lock().unwrap().pages
    }

    /// Keep the still receipt bounded even when thousands of candidates overflow.
    pub(crate) fn shot_report(&self, bytes: &[u8]) -> Value {
        if bytes.len() == self.sample_bytes() as usize && self.pipelines.evidence_tail_bytes != 0 {
            let (base, extra) = bytes.split_at(COUNTER_BYTES as usize);
            let mut out = self.describe(Some(base), false);
            let (_, extra) = classes::split(extra).expect("validated class evidence");
            let (trace, extra) = probe::trace::split(extra).expect("validated Lumen evidence");
            if !trace.is_empty() {
                out["counters"]["probe_trace"] = probe::trace::report(trace).expect("validated probe trace");
            }
            if !extra.is_empty() && out["counters"]["gi_contact"].is_object() {
                out["counters"]["gi_contact"]["corners"] =
                    crate::gi_contact::evidence::corner::report(
                        &extra[extra.len() - crate::gi_contact::evidence::corner::BYTES as usize..],
                    );
            }
            return out;
        }
        self.describe(Some(bytes), false)
    }

    fn describe(&self, bytes: Option<&[u8]>, include_instances: bool) -> Value {
        fn reason(w: &[u32]) -> Value {
            json!({"outside_page":w[0],"uncaptured":w[1],"wrong_geometry":w[2],"wrong_primitive":w[3],
                "wrong_finish":w[4],"back_facing":w[5],"depth_or_zero_weight":w[6],"no_indirect":w[7]})
        }
        let mut value = self.stats();
        let counts = bytes.filter(|b| b.len() == COUNTER_BYTES as usize).map(|data| {
            let words: [u32; 32] = bytemuck::pod_read_unaligned(&data[..128]);
            let visibility: [u32; 4] = bytemuck::pod_read_unaligned(&data[288..304]);
            let raster: [u32; 4] = bytemuck::pod_read_unaligned(&data[304..320]);
            let tiles: [u32; 6] = bytemuck::pod_read_unaligned(&data[392..416]);
            let [hits, packed, retained, confirmed]: [u32; 4] =
                bytemuck::pod_read_unaligned(&data[MODEL_START * 4..]);
            let mut coverage = json!({});
            for (name, row) in classes::KINDS.into_iter().zip(data[320..392].chunks_exact(12)) {
                let [valid, lookups, matched]: [u32; 3] = bytemuck::pod_read_unaligned(row);
                coverage[name] = json!({"captured_texels":valid,"lookups":lookups,"matched":matched,"fallback":lookups.checked_sub(matched)});
            }
            json!({
                "coverage_by_class":coverage,
                "gi_contact":crate::gi_contact::evidence::report(&data[464..groom::START * 4]),
                "groom":groom::report(&data[groom::START * 4..probe::START * 4]),
                "probe_filter":probe::report(&data[probe::START * 4..far::START * 4]),
                "far_field":far::report(&data[far::START * 4..MODEL_START * 4]),
                "nanite_models":{"hits":hits,"slot_plus_one":packed >> 8,"geometry":packed & 255,
                    "scope":"Static streamed model triangle lookups before card matching. Includes cache updates."},
                "direct_lighting":{"binned_tiles":tiles[0],"unbinned_tiles":tiles[1],
                    "shared_word_reads":tiles[2],"point_word_reads":tiles[3],
                    "prepared_words":tiles[4],"stale_words":tiles[5]},
                "multiview":{"covered_texels":raster[0],"raster_hits":raster[1],"confirmed_hits":raster[2],"ray_fallbacks":raster[3],
                    "retained_raster_hits":retained,"retained_confirmed_hits":confirmed},
                "visibility":{"reused_texels":visibility[0],"retraced_texels":visibility[1],
                    "moving_queries":visibility[2],"moving_overlaps":visibility[3]},
                "valid_texels": words[0], "invalid_texels": words[1], "outside_depth": words[2],
                "emissive_texels": words[3], "lookups": words[4], "unsupported": words[5],
                "unregistered": words[6], "outside_bounds": words[7], "matched": words[8],
                "rigid_matches": words[9], "no_coverage": words[10],"no_coverage_reason":reason(&words[16..24]),
                "fallback": u64::from(words[5])+u64::from(words[6])+u64::from(words[7])+u64::from(words[10]),
            })
        });
        if include_instances && counts.is_some() {
            let s = self.state.lock().unwrap();
            let (selected, others) = s.candidates.split_at(s.meshes as usize);
            let admitted: Vec<_> = selected
                .iter()
                .map(|item| {
                    let mut id = item.identity();
                    if let Owner::Static(k) = item.owner {
                        id["source_registration"] =
                            s.plans.get(&k).map_or(Value::Null, |p| p.describe());
                    }
                    id
                })
                .collect();
            // Include every dropped slot with its submitted source identifier.
            // Bounds on admitted instances expose stale-position failures.
            let dropped: Vec<_> = others
                .iter()
                .map(|x| match x.owner {
                    Owner::Static(key) => json!([x.slot, format!("{key:?}")]),
                    Owner::Rigid { kind, model, .. } => json!([x.slot, kind, model]),
                    Owner::Skinned { model, actor, .. } => json!([x.slot, "skinned", model, actor]),
                    Owner::Blades { rows, generation } => json!([x.slot, "blades", rows, generation]),
                })
                .collect();
            value["selected"] = json!(admitted);
            value["over_capacity"] = json!(dropped);
        }
        if self.radiosity_active() {
            value["radiosity"]["counts"] = bytes.filter(|b| b.len()==COUNTER_BYTES as usize).map_or(
                Value::Null, |raw| {
                    let w:[u32;32]=bytemuck::pod_read_unaligned(&raw[..128]);
                    let t:[u32;4]=bytemuck::pod_read_unaligned(&raw[416..432]);
                    json!({"rays":w[11],"cache_hits":w[12],"sky_misses":w[13],
                        "temporal":{"active":t[0]>0,"retained":t[0],"new_or_dynamic":t[1],
                            "capture_changed":t[2],"ray_changed":t[3]},
                        "uncached_hits":w[11].saturating_sub(w[12]+w[13]),
                        "integrated":w[14],"no_coverage_reason":reason(&w[24..32]),"invalidation_bits":w[15],"prior_valid":w[15]==0,
                        "filter_changed":w[15]&16!=0,"unbounded_indirect":w[15]&8!=0,"ownership_changed":w[15]&1!=0,"capture_changed":w[15]&2!=0,"ray_source_changed":w[15]&4!=0})
                });
        }
        value["radiance_cache"] = bytes.filter(|b| self.pipelines.native_cache && b.len() == COUNTER_BYTES as usize).map_or(Value::Null, |raw| {
            let w: [u32; 16] = bytemuck::pod_read_unaligned(&raw[128..192]);
            let change: [u32; 8] = bytemuck::pod_read_unaligned(&raw[192..224]);
            let support: [u32; 16] = bytemuck::pod_read_unaligned(&raw[224..288]);
            let weights = directional_weights(w[7], support);
            let refinement: [u32; 4] = bytemuck::pod_read_unaligned(&raw[432..448]);
            json!({"rays":w[0],"misses":w[1],"matched_cards":w[2],"relocated":w[3],"backfaces":w[4],"valid_probes":w[5],
                "attempted":w[6],"accepted":w[7],"accepted_geometry":w[15],"weights":weights,
                "refinement":{"retained":refinement[1],"moving":refinement[2],"depth_or_backface":refinement[3],
                    "new_or_disabled":refinement[0],"active":refinement[1]>0,
                    "scope":"Directions at blend time. A probe covered by a mover can keep its old tile at commit."},
                "revalidation":{"probes":change[0],"rays":u64::from(change[0])*64,"expired_probes":change[1],
                    "preserved_probes":change[0]-change[1],"moving_before":change[2],"moving_after":change[3],"distance_changed":change[4],
                    "became_empty":change[5],"became_occupied":change[6],"static_depth_change":change[7]},
                "reject":{"unsupported":w[8],"near":w[9],"unavailable":w[10],"projection":w[11],
                    "visibility_class":w[12],"blocked":w[13],"outside":w[14],"stale_motion":support[0],"moving_owner":support[1]}})
        });
        value["final_gather"] = bytes.filter(|b| b.len() == COUNTER_BYTES as usize).map_or(Value::Null, |raw| {
            let g:[u32;4] = bytemuck::pod_read_unaligned(&raw[448..464]);
            json!({"lite_receivers":g[0],"lite_fallback":g[1],"restir_receivers":g[2],"restir_fallback":g[3]})
        });
        value["counters"] = json!(counts);
        value
    }

    // Camera selection changes the directory but leaves a captured sample
    // meaningful. Retiring the atlas or clearing its owners does not.
    pub(crate) fn ownership(&self) -> [u64; 2] {
        [self.atlas, self.state.lock().unwrap().invalidations]
    }

    fn visibility_fallback(&self, s: &Resident) -> Option<&'static str> {
        if !self.pipelines.visibility {
            Some("shader requires a fresh visibility query")
        } else if !s.ready {
            Some("awaiting capture")
        } else if s.visibility.persistent == 0 && s.visibility.masked_pages != 0 {
            Some("all selected static pages may see a live alpha mask")
        } else if s.visibility.persistent == 0 {
            s.visibility.fallback.or(Some("no static pages selected"))
        } else {
            None
        }
    }

    /// Directory decisions for the attached regional draw. Measured texel
    /// counts continue to come only from the observed GPU counter bank.
    pub(crate) fn residency(&self) -> Value {
        let s = self.state.lock().unwrap();
        let capture = |(frame, reused, fresh): (u64, u32, u32)| {
            json!({"frame":frame, "reused_pages":reused, "recaptured_pages":fresh})
        };
        json!({"atlas":self.atlas,"invalidations":s.invalidations,"ready":s.ready,
            "first_capture":s.first_capture.map(capture),
            "last_capture":s.ready.then(|| capture((s.frames,s.visibility.reused,s.visibility.captured))),
            "fallback":self.visibility_fallback(&s)})
    }

    pub(crate) fn stats(&self) -> Value {
        let s = self.state.lock().unwrap();
        let candidates = s.candidates.len() as u32;
        let fallback = self.visibility_fallback(&s);
        let mut report = json!({"bound":true,"frames":s.frames,"generation":s.generation,"ready":s.ready,
        "shared_pipelines":self.regional,
        "registered_sources":s.plans.values().filter(|p| !p.cards.is_empty()).count(),
        "radiosity":{"active":self.radiosity_active(),"frames":self.radiosity_active().then_some(s.frames),
             "bytes":if self.radiosity_active(){radiosity::extra_bytes()}else{0},"counts":null,
             "filter":self.radiosity_active().then(|| s.controls.report()),
             "temporal":{"available":self.radiosity_active() && self.pipelines.visibility && s.controls.strength()>0.,
                "history_bytes":if self.radiosity_active(){radiosity::HISTORY_BYTES}else{0},
                "eligible_pages":if self.radiosity_active() && s.ready {s.visibility.direct_history}else{0},
                "fallback":if !self.radiosity_active(){Some("radiosity off")}else if s.controls.strength()==0.{Some("filter disabled")}else{fallback.or((s.visibility.reused==0).then_some("no retained page"))
                    .or((s.visibility.direct_history==0).then_some("mask within bounce reach"))}},
             "support":"Spatial two-band filtering on valid card samples. Only retained static pages with unchanged capture and incoming light can average direct estimates. The previous bounce still requires an unchanged whole scene."},
        "mesh_cards":s.meshes,"rigid_dynamic":s.rigid,"supported_candidates":candidates,
        "cards":s.pages,"page_budget":{"capacity":PAGES,"clustered":s.clustered,"outer_fallback":s.pages-s.clustered,"dropped_extra":s.omitted,
            "registrations":self.budget.describe(),"selected_sources":s.focus.describe()},"side_texels":RES,"bytes":self.bytes(),"observed":s.observed,
        "registration_by_class":s.registration(),
        "population":{"submitted":s.submitted,"capacity":MESHES,"over_capacity":candidates-s.meshes,
            "unavailable":s.submitted-candidates,"leaf_instances":s.leaves+s.blade_candidates,"skinned_instances":s.skinned_submitted,
            "shadow_leaf_twins":s.leaves,"geometric_blades":s.blade_candidates,"admitted_blades":s.blades,
            "skinned_admitted":s.skinned,"posed_figures_and_groves":s.skin-s.skinned_submitted-s.blade_candidates,
            "invalid_bounds_or_unsupported":s.submitted-candidates-s.leaves-(s.skin-s.skinned_candidates-s.blade_candidates)},
        "lifecycle":{"atlas":self.atlas,"identity":"RtKey or native rigid kind/model, TLAS slot and custom data per generation",
            "reuse_across_builds":s.visibility.retained_after_sync > 0,"invalidations":s.invalidations,"awaiting_sync":s.pending,
            "visibility":{"supported":self.pipelines.visibility,"reused_after_sync":s.visibility.retained_after_sync,
                "active":fallback.is_none(),"fallback":fallback,"static_pages":s.visibility.persistent,
                "masked_sources":s.visibility.masked_sources(),"masked_pages":s.visibility.masked_pages,
                "unbounded_indirect":s.visibility.indirect_veto()!=0,
                "moving_instances":s.moving,"moving_checks":fallback.is_none() && s.moving != 0,
                "reused_pages":s.visibility.reused,"recaptured_pages":s.visibility.captured,
                "total_reused_pages":s.visibility.total_reused,"total_recaptured_pages":s.visibility.total_captured,
                "evicted_pages":s.visibility.evicted,
                "bytes":if self.pipelines.visibility {residency::BYTES} else {0}},
            "planetary_changeset":false,"tile_seams":false,
            "rebase_transform":false,"nanite_page_events":false},
        "scope":"Submitted opaque static, rigid and live skinned TLAS instances. Page reuse retains static intersections only. Moving overlaps retrace in full. Material and lighting update every GI frame. Live skin and registered geometric grove blades recapture each pose. Pose proxies, unregistered blades and canopy hits use hit lighting. Shadow-only leaf twins have no GI lookups."});
        report["capture_settings"] = s.controls.capture_settings();
        let mut views = s.multiview.as_ref().map_or_else(
            || json!({"active":false,"fallback":"no eligible Nanite export or storage unavailable"}),
            multiview::Pass::stats,
        );
        if s.controls.trace_only {
            views["fallback"] = "multiview disabled, using traced first hits".into();
        }
        report["multiview"] = views;
        report
    }
}

/// Specialize only the unbounded lighting rays in the reviewed ports.
/// Visibility between known endpoints (including probe relocation and
/// card capture) still needs the full segment. Keep the original reach
/// for the light response and use identical limits for probe validation.
pub(crate) fn regional_queries(pass: &mut String) {
    if pass.contains("fn fc_far_query(")
        && requested(crate::look::shader_features())
        && crate::rt_scene::lumen_evidence::enabled()
    {
        far::instrument(pass);
    }
    fn redirect(pass: &mut String, call: &str, args: &str) {
        assert_eq!(
            pass.matches(call).count(),
            1,
            "unexpected Lumen ray binding for {call}"
        );
        *pass = pass.replacen(call, &format!("rt_secondary_hit_ex({args})"), 1);
    }

    if pass.contains("fn lr_trace(") {
        redirect(pass, "rt_hit(o,d,.001,reach)", "o,d,.001,reach,false,0.");
    }
    if pass.contains("fn lrc_relocate(") {
        for args in [
            "o,d,0.,limit,false,limit+1.",
            "o,d,0.,rc.frame_rot.w,true,0.",
            "origin,lrc_ray(i),0.,reach,false,reach+1.",
        ] {
            redirect(pass, &format!("rt_hit_ex({args})"), args);
        }
    }
}

pub(crate) fn shader(earth: String, pass: &str) -> String {
    let capture = pass.contains("fn lc_capture(");
    let trace = pass.contains("fn lr_trace(");
    let native = pass.contains("fn lrc_relocate(");
    let earth = if native || pass.contains("fn lrc_gather(") {
        earth
            .replace("// lc:member", "lrc_dynamic: bool,\n    // lc:member")
            .replace(
                "// lc:owner",
                "r.lrc_dynamic = (h.instance_custom_data & RT_DYN_BIT) != 0u;\n    // lc:owner",
            )
    } else {
        earth
    };
    if !capture
        && !trace
        && ((!native && !pass.contains("fn rt_trace("))
            || !requested(crate::look::shader_features()))
    {
        return earth;
    }
    let radio = radiosity::lumen_radiosity_enabled();
    let earth = if radio && (capture || trace) {
        radiosity::direct(earth)
    } else {
        earth
    };
    let lookup = if capture || trace || radio || native {
        ""
    } else {
        "let cached = lc_surface(h, o + d * h.t, sky, reach);\n    if (cached.w > 0.) { return cached.xyz; }"
    };
    let mut s=earth.replace("// lc:member","card: vec4u, card_finish: vec2f, card_material:u32,")
        .replace("// lc:finish","r.card_finish = m_hit.params.xy; r.card_material=mi;")
        .replace("// lc:owner","r.card = vec4u(h.instance_index + 1u, h.instance_custom_data, h.geometry_index, h.primitive_index);")
        .replace("// lc:lookup",lookup);
    s.push('\n');
    let mut cards = crate::look::sf_select(crate::wgsl!("scene.wgsl"));
    if crate::rt_scene::lumen_evidence::enabled() {
        multiview::instrument(&mut cards);
    }
    let cards = if radio {
        radiosity::layout(cards, trace)
    } else {
        cards
    };
    s.push_str(&format!(
        "const LC_SKIN_FIRST: u32 = {}u; const LC_SKIN_SPANS: u32 = {}u; const LC_RADIOSITY_TRACE = {trace};\n",
        crate::rt_match::SKIN_GEO_FIRST, crate::rt_match::CARD_BOUNDS_START
    ));
    s.push_str(&cards);
    if native {
        classes::instrument(&mut s);
    }
    projected::instrument(&mut s, pass);
    s
}

pub(crate) fn capture_source() -> String {
    capture_source_with_sharing(true)
}

fn capture_source_with_sharing(share: bool) -> String {
    let shader = crate::wgsl!("scene_capture.wgsl");
    let radio = radiosity::lumen_radiosity_enabled();
    let mut src = if radio {
        crate::rt_scene::module_source(&radiosity::capture(shader))
    } else {
        crate::rt_scene::module_source(shader)
    };
    // Only the capture writer runs in card tiles. Keep the native grid
    // traversal, fixture handling and per-point shadow tests intact.
    if share {
        crate::rt_waves::swap(
            &mut src,
            "// lc:prepare-lights",
            "lc_tile_prepare(id.xy, page.center, extent.xy, axis);",
        );
        crate::rt_waves::swap(
            &mut src,
            "rt_local_count[(*c).x + 1u + word] & rt_local_count[(*c).z + 1u + word]",
            "lc_tile_word((*c).x, (*c).z, word)",
        );
    }
    if radio && share && card_lamps::bytes() != 0 {
        card_lamps::instrument(&mut src);
    }
    // Radiosity already evaluates direct light only once. For the two
    // sky endpoints on ordinary cards, share just the sky-independent
    // queries. Keep every other lookup and the finish in the native path.
    if share && !radio {
        src = src
            .replace(
                "rt_sun_visible(sun_o, l, reach)",
                "lc_sun(sky, sun_o, l, reach)",
            )
            .replace(
                "rt_eval_local_lights(p, h.n, h, -d, &local_metal)",
                "lc_local(sky, p, h.n, h, -d, &local_metal)",
            );
    }
    if residency::supported() {
        // Only this writer needs the hit records. Append them after the
        // existing atlas so all readers retain the same bindings and offsets.
        if !radio {
            crate::rt_waves::swap(
                &mut src,
                "texels: array<LcTexel>,",
                "texels: array<LcTexel,76800>,",
            );
        }
        crate::rt_waves::swap(
            &mut src,
            "// lc:records",
            "intersections: array<RtHitRecord,76800>,",
        );
        if crate::rt_scene::lumen_evidence::enabled() {
            crate::rt_waves::swap(&mut src, "lc_observe(72u);", r#"
            lc_observe(72u);
            let provenance = (lc.intersections[dst].hit.x >> 17u) & 3u;
            if (provenance == 1u) { lc_observe(158u); }
            if (provenance == 2u) { lc_observe(159u); }"#);
        }
        src = crate::rt_waves::split_query(src);
    }
    src
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::naga;
    fn tile(slot: u32, x: f32) -> Instance {
        Instance {
            slot,
            custom: slot + 8,
            min: Vec3::new(x, -1., -1.),
            max: Vec3::new(x, 1., 1.),
            owner: Owner::Static(crate::rt_scene::RtKey::Model(slot)),
        }
    }
    #[test]
    fn lumen_surface_cache_retires_reused_slots_and_invalid_bounds() {
        let mut candidates: Vec<_> = (0..64).rev().map(|i| tile(i, i as f32)).collect();
        let live = select(Vec3::ZERO, &mut candidates);
        assert_eq!(live.len(), MESHES as usize);
        let thin = directory(
            &[Instance {
                custom: 0,
                ..tile(0, 0.)
            }],
            1,
        );
        let at = 4 + SLOTS as usize;
        assert_eq!(thin[4], 1);
        assert_eq!(f32::from_bits(thin[at + 4]), 0.01);
        assert_eq!(thin[at + 8], 1);
        assert_eq!(thin[at + 9], 0);
        let words = directory(live, 1);
        assert_eq!(words[0], MESHES);
        assert_eq!(words[4], 1);
        assert_eq!(words[4 + 50], 0);
        let mut moved: Vec<_> = [tile(0, f32::NAN), tile(21, 50.)]
            .into_iter()
            .filter(Instance::supported)
            .collect();
        let reloaded = directory(select(Vec3::ZERO, &mut moved), 2);
        assert_eq!(reloaded[4], 0);
        assert_eq!(reloaded[4 + 21], 1);
        assert_eq!(reloaded[2], 2);
        assert_eq!(reloaded[4 + SLOTS as usize], 50f32.to_bits());
        assert_eq!(reloaded[12 + SLOTS as usize], 22);
        assert_eq!(directory(&[], 3)[4 + 21], 0);
    }
    #[test]
    fn lumen_surface_cache_reselects_at_capacity_and_invalidates_before_reuse() {
        let mut resident = Resident {
            candidates: (0..53).map(|i| tile(i, i as f32)).collect(),
            ..Default::default()
        };
        let words = resident.directory(Vec3::ZERO);
        assert_eq!(words[0], 0);
        assert_eq!(words[4], 1);
        assert_eq!(words[4 + 52], 0);
        resident.ready = true;
        resident.observed = true;
        assert!(!resident.camera_changed_selection(Vec3::new(1., 0., 0.)));
        let far = Vec3::new(52., 0., 0.);
        assert!(resident.camera_changed_selection(far));
        let words = resident.directory(far);
        assert!(!resident.ready && !resident.observed);
        assert_eq!(words[0], 0);
        assert_eq!(words[4], 0);
        assert_eq!(words[4 + 52], 50);
        assert_eq!(resident.generation, 2);
        resident.submitted = 53;
        resident.ready = true;
        assert!(resident.invalidate());
        assert!(!resident.invalidate());
        assert!(resident.pending && !resident.ready && resident.candidates.is_empty());
        assert_eq!(resident.invalidations, 1);
        let mut person = tile(1, 0.);
        person.owner = Owner::Rigid {
            kind: crate::rt_scene::RT_DYN_KIND_PERSON,
            model: 7,
            card_actor: None,
            rigid_transform: None,
        };
        assert!(!person.supported());
        let mut stale = tile(2, 0.);
        stale.slot = SLOTS;
        assert!(!stale.supported());
    }

    #[test]
    fn lumen_surface_cache_grove_owners_exclude_shadow_twins_and_retire() {
        use crate::rt_scene::{RT_DYN_BIT, RT_LEAF_BIT};
        let blades = |generation| Instance {
            custom: RT_DYN_BIT | 7,
            owner: Owner::Blades { rows: [10, 11], generation },
            ..tile(1, 2.)
        };
        let mut invalid = blades(1);
        invalid.custom |= RT_LEAF_BIT;
        assert!(!invalid.supported());
        invalid.custom = 7;
        assert!(!invalid.supported());
        let mut r = Resident {
            submitted: 3,
            skin: 1, // one posed pair
            leaves: 1, // one shadow-only twin
            ..Default::default()
        };
        for generation in [1, 2] {
            r.register_candidates([tile(0, 0.), blades(generation)].into_iter());
            let words = r.directory(Vec3::ZERO);
            let at = 4 + SLOTS as usize + (words[5] - 1) as usize * 12;
            assert_eq!(&words[at + 8..at + 12], &[2, RT_DYN_BIT | 7, u32::MAX, 11]);
            let classes = r.registration();
            assert_eq!(classes["static"]["admitted"], 1);
            assert_eq!(classes["leaf"], json!({"submitted":2,"admitted":1,"fallback":1}));
            assert_eq!(classes["skinned_figures_and_groves"]["submitted"], 0);
            assert_eq!(classes["other_or_invalid"]["submitted"], 0);
            let blade = &r.candidates[(words[5] - 1) as usize];
            assert_eq!(blade.identity()["source"]["source_generation"], generation);
        }
        assert!(r.invalidate());
        assert_eq!(r.registration()["leaf"]["submitted"], 0);
    }

    #[test]
    fn lumen_surface_cache_reports_registration_and_fallback_by_class() {
        let mut r = Resident {
            submitted: MESHES + 8,
            skin: 2,
            leaves: 3,
            ..Default::default()
        };
        let rigid = |slot, kind, x| Instance {
            owner: Owner::Rigid { kind, model: 12, card_actor: None, rigid_transform: None },
            ..tile(slot, x)
        };
        r.register_candidates((0..MESHES).map(|i| tile(i, i as f32)).chain([
            rigid(MESHES, crate::rt_scene::RT_DYN_KIND_PROP, 0.),
            rigid(MESHES + 1, crate::rt_scene::RT_DYN_KIND_VEHICLE, 80.),
            rigid(MESHES + 2, crate::rt_scene::RT_DYN_KIND_PERSON, 0.),
        ]));
        let words = r.directory(Vec3::ZERO);
        assert_ne!(words[4 + MESHES as usize], 0);
        assert_eq!(words[5 + MESHES as usize], 0);
        assert_eq!(words[6 + MESHES as usize], 0);
        let near = r.registration();
        assert_eq!(near["static"]["fallback"], 1);
        assert_eq!(
            near["rigid"],
            json!({"submitted":2,"admitted":1,"fallback":1})
        );
        for (class, count) in [
            ("posed_people", 1),
            ("skinned_figures_and_groves", 2),
            ("leaf", 3),
        ] {
            assert_eq!(
                near[class],
                json!({"submitted":count,"admitted":0,"fallback":count})
            );
        }
        let words = r.directory(Vec3::X * 80.);
        assert_eq!(words[4 + MESHES as usize], 0);
        assert_ne!(words[5 + MESHES as usize], 0);
        assert_eq!(words[6 + MESHES as usize], 0);
        assert!(r.invalidate());
        for class in r.registration().as_object().unwrap().values() {
            assert_eq!(class, &json!({"submitted":0,"admitted":0,"fallback":0}));
        }
    }

    #[test]
    fn lumen_surface_cache_shaders_and_switches() {
        fn validate(src: &str) {
            let m = naga::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&m)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
        }
        for f in [
            crate::look::ShaderFeatures {
                rt_gi: true,
                ..crate::look::ShaderFeatures::NONE
            },
            crate::look::ShaderFeatures {
                rt_gi: true,
                rt_refine: true,
                ..crate::look::ShaderFeatures::NONE
            },
            crate::look::ShaderFeatures {
                rt_gi: true,
                rt_refine: true,
                surface_lighting: true,
                radiance_cache: true,
                ..crate::look::ShaderFeatures::NONE
            },
        ] {
            crate::look::with_shader_features(f, || {
                let source = |on| {
                    with_lumen_surface_cache(on, || super::super::super::lumen_source(true, false))
                };
                let ordinary = source(false);
                validate(&ordinary);
                with_lumen_surface_cache(true, || {
                    assert!(requested(f));
                    validate(&capture_source());
                    validate(&crate::rt_gi::shader_source());
                    validate(&source(true));
                    validate(&super::super::super::lumen_source(false, true));
                    radiosity::with_lumen_radiosity(true, || {
                        validate(&capture_source());
                        validate(&radiosity::source());
                        validate(&crate::rt_gi::shader_source());
                        validate(&source(true));
                        validate(&super::super::super::lumen_source(false, true));
                    });
                });
                assert_eq!(source(false), ordinary);
            });
        }
        with_lumen_surface_cache(true, || {
            assert!(!requested(crate::look::ShaderFeatures::NONE));
            assert!(!requested(crate::look::ShaderFeatures {
                rt_gi: true,
                path_trace: true,
                ..crate::look::ShaderFeatures::NONE
            }));
        });
    }
}
