//! `--probe-aim-rays` (off): a probe aims its rays by what it saw the last frame (aim.wgsl).
//!
//! The ray count is the even plan's (or fewer): the dim 2 x 2 blocks of cells share a ray and
//! the brightest cells take the saved ones, at most four each. Every visible block keeps a
//! ray, so a light that comes on is found. A probe whose surface had no probe the last frame
//! traces the even plan. The gather reads the same atlas, one value a cell.
//!
//! Three steps in the probe trace's pass: the plan (per probe, from the reprojected last
//! frame), the ray and shade kernels of `--ray-waves` writing by ray into a second atlas, and
//! the resolve into the atlas by cell. The shaders and buffers are made with the switch or in a
//! lab (toggle `probe_aim_rays`); off, no other text changes and nothing of this runs. It
//! needs `--ray-waves`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use super::waves::{self, ProbeTargets, ProbeWaves, Shared};
use crate::rt_waves::swap;

pub const SWITCHES: [&str; 2] = ["--probe-aim-rays", "--no-probe-aim-rays"];
const TOGGLE: &str = "probe_aim_rays";
pub(crate) const PLAN: u32 = 41;
const BEFORE: u32 = 42;
const AFTER: u32 = 43;
const SLOTS: u32 = 44;
const COUNTS: u32 = 45;
const PLAN_WORDS: u64 = 128;
const GUIDE_WORDS: u64 = 9 + 64;
const COUNT_BYTES: u64 = 24;
const NAMES: [&str; 6] = ["rays", "even_rays", "shared_blocks", "cells_with_more_rays", "probes", "probes_without_last_frame"];

/// The counts of a recent frame.
static SEEN: Mutex<Option<[u32; 6]>> = Mutex::new(None);

#[cfg(test)]
thread_local! { static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) }; }

#[cfg(test)]
pub(crate) fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED.with(|f| f.set(self.0));
        }
    }
    let _restore = Restore(FORCED.with(|f| f.replace(Some(on))));
    body()
}

fn asked() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.with(std::cell::Cell::get) {
        return on;
    }
    crate::facade::last_switch(super::super::process_args(), SWITCHES[0], SWITCHES[1])
}

pub(crate) fn build() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.with(std::cell::Cell::get) {
        return on;
    }
    asked() || crate::lab::enabled()
}

pub(crate) fn requested() -> bool {
    crate::lab::toggle_bool(TOGGLE, asked())
}

/// Whether this frame is to aim. `waves`: the probe trace runs in ray waves; without them the
/// log says so, once, and the trace stays even.
pub(crate) fn active(waves: bool) -> bool {
    let on = requested();
    if on && !waves {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            eprintln!("{}: off, it needs --ray-waves", SWITCHES[0]);
        }
    }
    let on = on && waves;
    if !on {
        *SEEN.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
    on
}

/// `rendering.probe_aim`: null unless a recent frame aimed.
pub fn status() -> serde_json::Value {
    let seen = *SEEN.lock().unwrap_or_else(|e| e.into_inner());
    seen.map_or(serde_json::Value::Null, counts_json)
}

fn counts_json(counts: [u32; 6]) -> serde_json::Value {
    serde_json::Value::Object(NAMES.iter().zip(counts).map(|(name, n)| (name.to_string(), n.into())).collect())
}

/// Readbacks can complete after a cut, a resize or a return from even
/// sampling. Only report plans from this atlas and this run of guided frames.
#[derive(Default)]
pub(crate) struct Recent(Mutex<Option<(u64, [u32; 6])>>);

impl Recent {
    pub(crate) fn since(&self, first: u64) -> Option<serde_json::Value> {
        let last = *self.0.lock().unwrap_or_else(|e| e.into_inner());
        let (frame, counts) = last.filter(|(frame, _)| *frame >= first)?;
        let mut report = counts_json(counts);
        report["gi_frame"] = frame.into();
        report["same_ray_count"] = (counts[0] == counts[1]).into();
        Some(report)
    }
}

/// The frame's point in a cell, as `source` traces it.
fn offsets(source: &str, text: &str) -> String {
    let jitter = source.contains("fn lp_offset(");
    text.replace("PA_OFFSET", if jitter { "lp_offset(lp_cls)" } else { "vec2f(.5)" })
        .replace("PA_SET_CLASS", if jitter { "lp_cls = lp_class(tile);" } else { "" })
}

fn sections() -> (&'static str, &'static str, &'static str) {
    let (shared, rest) = crate::wgsl!("aim.wgsl").split_once("// pa:rays\n").expect("aim rays part");
    let (rays, passes) = rest.split_once("// pa:passes\n").expect("aim passes part");
    (shared, rays, passes)
}

const DIRECTION: &str = "    let d = lp_direction(gid.xy % 8u);\n";

/// The probe ray kernel with each lane's ray taken from the plan.
pub(crate) fn rays_source(mut s: String) -> String {
    swap(&mut s, DIRECTION, "    let pa_word = pa_ray(gid.xy);
    if (pa_word == PA_NONE) { lp_keep_other(lp_ray_index(gid.xy), RT_REC_NONE, vec3f(0.), vec4f(0.)); return; }
    let d = pa_direction(pa_word);
");
    let (shared, rays, _) = sections();
    let part = offsets(&s, &format!("{shared}{rays}"));
    s.push_str(&part);
    s
}

/// The module of the plan and the resolve: the probe trace's source (its bindings and
/// helpers), the cull's mask, the probe list and the entries.
pub(crate) fn pass_source(trace: &str) -> String {
    let mut s = trace.to_owned();
    s.push_str(crate::wgsl!("probe_cull.wgsl"));
    let mut s = super::jitter::appended(s);
    s.push_str(waves::probe_declarations());
    let (shared, _, passes) = sections();
    let part = offsets(trace, &format!("{shared}{passes}"))
        .replace("PA_GUIDE_WORDS", &format!("{GUIDE_WORDS}u"));
    s.push_str(&part);
    s
}

pub(crate) struct Aim {
    waves: ProbeWaves,
    layout: wgpu::BindGroupLayout,
    /// The plan of all cells, of the read ones, and the resolve.
    pipelines: [wgpu::ComputePipeline; 3],
}

pub(crate) struct Targets {
    waves: ProbeTargets,
    plan: wgpu::Buffer,
    counts: wgpu::Buffer,
    readback: wgpu::Buffer,
    pending: Arc<AtomicBool>,
    pub(crate) recent: Arc<Recent>,
    /// The plan's and the resolve's group, per parity of the frame.
    groups: [wgpu::BindGroup; 2],
}

fn group_layout(d: &wgpu::Device, label: &str, entries: &[wgpu::BindGroupLayoutEntry]) -> wgpu::BindGroupLayout {
    d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
}

fn entries(output: wgpu::BindGroupLayoutEntry) -> Vec<wgpu::BindGroupLayoutEntry> {
    let slots = wgpu::BindGroupLayoutEntry {
        binding: SLOTS,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    let mut out = vec![output, slots];
    out.extend([PLAN, BEFORE, AFTER, COUNTS, 26].map(waves::storage));
    out
}

impl Aim {
    /// `source`: the probe trace's.
    pub(crate) fn new(d: &wgpu::Device, shared: &Shared<'_>, output: wgpu::BindGroupLayoutEntry, source: &str) -> Self {
        let mut waves = ProbeWaves::new(d, shared, &[output], source, false, &super::hit_cache::PROBES, |text| text);
        waves.rewrite_rays(d, shared, &[output, waves::storage(PLAN)], source, rays_source);
        // The plan and the resolve differ in what they use of group 2: one layout holds both.
        let layout = group_layout(d, "Lumen probe aim", &entries(output));
        let pipeline_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Lumen probe aim"),
            bind_group_layouts: &[Some(shared.scene.bind_group_layout()), Some(shared.frame), Some(&layout)],
            immediate_size: 0,
        });
        let text = pass_source(source);
        let pipelines = ["pa_plan_all", "pa_plan_read", "pa_resolve"]
            .map(|entry| waves::pipeline_of(d, &pipeline_layout, "lumen-probe-aim", entry, &text));
        Self { waves, layout, pipelines }
    }

    /// Room for the probes of `grid`, writing into `atlas`. None as `ProbeWaves::targets`.
    pub(crate) fn targets(&self, d: &wgpu::Device, atlas: &wgpu::TextureView, grid: (u32, u32)) -> Option<Targets> {
        let probes = u64::from(grid.0) * u64::from(grid.1);
        let slots = super::super::target(d, "Lumen aimed rays' radiance", (grid.0 * 8, grid.1 * 8),
            super::super::GI_FORMAT, wgpu::TextureUsages::STORAGE_BINDING);
        use wgpu::BufferUsages as U;
        let buffer = |label: &str, size: u64, usage: U| waves::buffer(d, label, size, usage);
        let plan = buffer("Lumen probe aim plan", 4 * PLAN_WORDS * probes, U::STORAGE | U::COPY_SRC);
        let guides = [0, 1].map(|_| buffer("Lumen probe aim guide", 4 * GUIDE_WORDS * probes, U::STORAGE | U::COPY_SRC));
        let counts = buffer("Lumen probe aim counts", COUNT_BYTES, U::STORAGE | U::COPY_SRC | U::COPY_DST);
        let readback = buffer("Lumen probe aim counts read", COUNT_BYTES, U::MAP_READ | U::COPY_DST);
        let waves = self.waves.targets_of(d, &slots, grid, &[], &[(PLAN, &plan)])?;
        let group = |parity: usize| {
            let buffers = [(PLAN, &plan), (BEFORE, &guides[parity ^ 1]), (AFTER, &guides[parity]), (COUNTS, &counts),
                (26, waves.list())];
            let mut entries = vec![
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(atlas) },
                wgpu::BindGroupEntry { binding: SLOTS, resource: wgpu::BindingResource::TextureView(&slots) },
            ];
            entries.extend(buffers.map(|(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }));
            d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("Lumen probe aim"), layout: &self.layout, entries: &entries })
        };
        let groups = [group(0), group(1)];
        Some(Targets { waves, plan, counts, readback, pending: Default::default(), recent: Default::default(), groups })
    }

    /// Encode before the pass of `dispatch`.
    pub(crate) fn reset(&self, enc: &mut wgpu::CommandEncoder, t: &Targets) {
        self.waves.reset(enc, &t.waves);
        enc.clear_buffer(&t.counts, 0, None);
    }

    /// Plan, rays, shading and resolve, with the shared groups 0, 1 and 3 already set.
    /// `cull`: plan only the directions a receiver reads.
    pub(crate) fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, t: &Targets, cull: bool, grid: (u32, u32), frame: u64) {
        let parity = (frame % 2) as usize;
        pass.set_pipeline(&self.pipelines[usize::from(cull)]);
        pass.set_bind_group(2, &t.groups[parity], &[]);
        pass.dispatch_workgroups(grid.0, grid.1, 1);
        self.waves.dispatch(pass, &t.waves, false, grid);
        pass.set_pipeline(&self.pipelines[2]);
        pass.set_bind_group(2, &t.groups[parity], &[]);
        pass.dispatch_workgroups_indirect(t.waves.groups(), 0);
    }

    /// Encode after the pass of `dispatch`: the hit cells' counts, and this frame's plan
    /// counts for `status` (read back without waiting).
    pub(crate) fn observe(&self, enc: &mut wgpu::CommandEncoder, t: &Targets, frame: u64) -> Option<[u32; 2]> {
        if !t.pending.swap(true, Ordering::AcqRel) {
            enc.copy_buffer_to_buffer(&t.counts, 0, &t.readback, 0, COUNT_BYTES);
            let recent = t.recent.clone();
            let (buffer, pending) = (t.readback.clone(), t.pending.clone());
            enc.map_buffer_on_submit(&t.readback, wgpu::MapMode::Read, .., move |result| {
                if result.is_ok() {
                    if let Ok(bytes) = buffer.slice(..).get_mapped_range() {
                        let mut counts = [0u32; 6];
                        for (n, b) in counts.iter_mut().zip(bytes.chunks_exact(4)) {
                            *n = u32::from_le_bytes(b.try_into().expect("four bytes"));
                        }
                        *recent.0.lock().unwrap_or_else(|e| e.into_inner()) = Some((frame, counts));
                        *SEEN.lock().unwrap_or_else(|e| e.into_inner()) = Some(counts);
                    }
                    buffer.unmap();
                }
                pending.store(false, Ordering::Release);
            });
        }
        self.waves.observe(enc, &t.waves)
    }
}

#[test]
fn lumen_probe_aim_does_not_report_a_plan_from_before_a_cut() {
    let recent = Recent::default();
    assert!(recent.since(1).is_none());
    *recent.0.lock().unwrap() = Some((7, [252, 252, 0, 0, 7, 7]));
    let plan = recent.since(5).unwrap();
    assert_eq!(plan["gi_frame"], 7);
    assert_eq!(plan["same_ray_count"], true);
    assert!(recent.since(8).is_none());
    *recent.0.lock().unwrap() = Some((8, [249, 252, 0, 0, 7, 7]));
    assert_eq!(recent.since(8).unwrap()["same_ray_count"], false);
}

#[cfg(test)]
impl Targets {
    pub(crate) fn plan(&self) -> &wgpu::Buffer {
        &self.plan
    }

    pub(crate) fn counts(&self) -> &wgpu::Buffer {
        &self.counts
    }
}

#[cfg(test)]
#[path = "aim_tests.rs"]
pub(crate) mod tests;
