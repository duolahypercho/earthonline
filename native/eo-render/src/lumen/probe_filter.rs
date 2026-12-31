//! `--probe-spatial-filter` (off): the screen probes share radiance with their
//! neighbours before the gather (probe_filter.wgsl). The lab's toggle
//! `probe_spatial_filter` takes 0 (off), 1 (the four beside) or 2 (the eight
//! round, 1-2-1: what the launch switch gives).
//!
//! One pass in probe space between the trace and the gather, from the traced
//! atlas into a second one that the gather reads. No ray. The trace notes each
//! hit's distance in the atlas alpha for it. The pass and the second atlas are
//! made when the switch is on, or in a lab (toggle `probe_spatial_filter`, a
//! uniform: off, the pass copies). Otherwise every shader text is as before.
//! Not together with `--lumen-adaptive-probes`, which read the traced atlas:
//! with both, the filter is left out and the log says so.

use crate::rt_waves::swap;

pub const SWITCHES: [&str; 2] = ["--probe-spatial-filter", "--no-probe-spatial-filter"];
const TOGGLE: &str = "probe_spatial_filter";
pub(crate) const BINDING: u32 = 40;
/// The probe itself, the four beside it, then the four at its corners.
const STEPS: [[i32; 2]; 9] = [[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1], [-1, -1], [1, -1], [-1, 1], [1, 1]];
/// 1-2-1 by 1-2-1, in the order of `STEPS`.
const BINOMIAL: [f32; 9] = [4.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0];

fn tables() -> String {
    let steps = STEPS.map(|[x, y]| format!("vec2i({x}, {y})")).join(", ");
    let weights = BINOMIAL.map(|w| format!("{w:?}")).join(", ");
    format!("const LPF_STEPS = array<vec2i, 9>({steps});\nconst LPF_BINOMIAL = array<f32, 9>({weights});")
}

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
    (asked() || crate::lab::enabled()) && !super::speed::Experiment::adaptive_probes().launched()
}

/// 0 off, 1 the cross, 2 the 3x3 (the launch switch's). The shader reads
/// `u32(rt.jitter.x) / 2u` (rt_gi.rs adds twice this to the point, under 1).
pub(crate) fn code() -> f32 {
    let mode = crate::lab::toggle_u32(TOGGLE, if asked() { 2 } else { 0 }).min(2);
    if mode == 0 {
        return 0.0;
    }
    // The adaptive probes' gather reads the traced atlas: the two are not on
    // together, and the filter is the one that yields.
    if !build() || super::speed::Experiment::adaptive_probes().active() {
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("{}: ignored, the adaptive probes are on", SWITCHES[0]);
        }
        return 0.0;
    }
    mode as f32
}

const STORE: &str = "textureStore(rt_out_a, hp, vec4f(irr / LK_PI, open));";
const STORE_NOTED: &str = "textureStore(rt_out_a, hp, vec4f(irr / LK_PI, select(open, -max(lp_hit_t, .01), rt.jitter.x >= 1. && open <= 0. && lp_hit_t > 0.)));";
const MISS: &str = "        open = 1.0;\n";
const SCREEN_HIT: &str = "            l = candidate.radiance;\n            open = 0.;\n";
const FIELD_END: &str = "    size: vec4<u32>,\n};";
const FIELD: &str = "    size: vec4<u32>,\n    jitter: vec4<f32>,\n};";

/// The probe trace's source, noting each hit's distance. Unchanged when the
/// filter is not built, and for a source that is not the probe trace.
pub(crate) fn specialize(mut s: String) -> String {
    if !build() || !s.contains(STORE) {
        return s;
    }
    if s.contains(FIELD_END) {
        swap(&mut s, FIELD_END, FIELD);
    }
    swap(&mut s, STORE, STORE_NOTED);
    swap(&mut s, MISS, &format!("{MISS}        lp_hit_t = select(0., h.t, h.hit);\n"));
    if s.contains(SCREEN_HIT) {
        swap(&mut s, SCREEN_HIT, &format!("{SCREEN_HIT}            lp_hit_t = candidate.distance;\n"));
    }
    s.push_str("\nvar<private> lp_hit_t: f32;\n");
    s
}

/// The texts added after `specialize`: the culled directions, and the screen's
/// distance carried from the ray kernel to the shade kernel.
pub(crate) fn appended(mut s: String) -> String {
    if !s.contains("var<private> lp_hit_t: f32;") {
        return s;
    }
    for (old, new) in [
        ("if (!lp_cull_read(lp_lane)) { lp_keep_other(lp_ray_index(gid.xy), RT_REC_NONE, vec3f(0.), vec4f(0.)); textureStore(rt_out_a, hp, vec4f(0.)); return; }",
            "if (!lp_cull_read(lp_lane)) { lp_keep_other(lp_ray_index(gid.xy), RT_REC_NONE, vec3f(0.), vec4f(0.)); textureStore(rt_out_a, hp, vec4f(0., 0., 0., select(0., -60000., rt.jitter.x >= 1.))); return; }"),
        ("if (!lp_cull_read(lp_lane)) { textureStore(rt_out_a, hp, vec4f(0.)); return; }",
            "if (!lp_cull_read(lp_lane)) { textureStore(rt_out_a, hp, vec4f(0., 0., 0., select(0., -60000., rt.jitter.x >= 1.))); return; }"),
        ("lp_keep_other(lp_ray_index(gid.xy), RT_REC_SCREEN, l, vec4f(d, 0.));",
            "lp_keep_other(lp_ray_index(gid.xy), RT_REC_SCREEN, l, vec4f(d, lp_hit_t));"),
        ("    if (lp_r.rec.hit.x == RT_REC_SCREEN) {\n", "    if (lp_r.rec.hit.x == RT_REC_SCREEN) {\n        lp_hit_t = lp_r.dir.w;\n"),
    ] {
        if s.contains(old) {
            swap(&mut s, old, new);
        }
    }
    s
}

/// The filter's module: the probe trace's source (its bindings and helpers)
/// with the filter's entry.
pub(crate) fn source(trace: &str) -> String {
    let (own, direction) = if trace.contains("fn lp_direction_at(") {
        ("lp_direction_at(cell, lp_class(t0))", "lp_direction_at(cell, lp_class(t))")
    } else {
        ("lp_direction(cell)", "lp_direction(cell)")
    };
    let filter = crate::wgsl!("probe_filter.wgsl").replace("LPF_TABLES", &tables()).replace("LPF_OWN", own).replace("LPF_DIRECTION", direction);
    format!("{trace}\n{}", crate::gi_contact::filter(crate::room_shared_weights::filter(filter, trace)))
}

/// The pass: its pipeline and, per size of the atlas, the second atlas and the
/// group that reads the traced one.
pub(crate) struct Filter {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

impl Filter {
    pub(crate) fn new(d: &wgpu::Device, scene: &wgpu::BindGroupLayout, frame: &wgpu::BindGroupLayout, output: wgpu::BindGroupLayoutEntry, trace: &str) -> Self {
        let label = Some("Lumen probe filter");
        let input = wgpu::BindGroupLayoutEntry {
            binding: BINDING,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label, entries: &[output, input] });
        let groups = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &[Some(scene), Some(frame), Some(&layout)],
            immediate_size: 0,
        });
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label, source: wgpu::ShaderSource::Wgsl(source(trace).into()) });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label,
            layout: Some(&groups),
            module: &module,
            entry_point: Some("rt_probe_filter"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { pipeline, layout }
    }

    /// The group that filters `traced` into `filtered`.
    pub(crate) fn group(&self, d: &wgpu::Device, traced: &wgpu::TextureView, filtered: &wgpu::TextureView) -> wgpu::BindGroup {
        d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Lumen probe filter"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(filtered) },
                wgpu::BindGroupEntry { binding: BINDING, resource: wgpu::BindingResource::TextureView(traced) },
            ],
        })
    }

    /// `probes`: the probe tiles of the view. Groups 0 and 1 are set.
    pub(crate) fn encode(&self, pass: &mut wgpu::ComputePass<'_>, group: &wgpu::BindGroup, probes: (u32, u32)) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(2, group, &[]);
        pass.dispatch_workgroups(probes.0, probes.1, 1);
    }
}

#[cfg(test)]
#[path = "probe_filter_tests.rs"]
mod tests;
