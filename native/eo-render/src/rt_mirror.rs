//! `--car-sharp-reflections` (opt-in): exact mirror rays at full resolution for the near,
//! smooth, opaque surfaces of the traced G-buffer, a car's lacquer and chrome first. The
//! half-resolution reflection (rt_reflect.rs) stays under it for every other pixel, and takes
//! over where the depth, the roughness or the cap fades the mirror ray out.
//!
//! The pass (rt_mirror.wgsl) counts the eligible pixels by depth, finds the depth at which
//! they fit the cap, lists them and traces the list with an indirect dispatch. It writes the
//! glass pass's full-resolution target at the pixels that are not glass: light in rgb, the
//! ray's share in a. So it needs `--glass-rt`.
//!
//! The switch also skips a ray's own coarser copy of the car in the opaque trace, keeps the
//! cars' own module when a dog's ground marks follow the people (agents.rs), traces the cars'
//! maps only for cars in view (agents_car_rt.rs), and leaves the ambient occlusion off the
//! lacquer's traced light (`coat`).
//!
//! Every change to a shader is spliced in here, so without the switch the text is unchanged.
//!
//! In the shared engine, launched with the switch, a job's side can set `car_sharp_reflections`
//! (0: the picture without the pass, the skip and the maps' view test), `mirror_skip` (0: no
//! skip), `mirror_cap` (pixels), `mirror_view` (1 what the rays met, 2 how far, 3 their light,
//! 4 the skips), `mirror_stats` (1: counts in the log) and `mirror_probe` (0xYYYYXXXX: one
//! pixel's ray in the log).

use crate::rt_scene::RtScene;
use crate::rt_waves::Counts;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use wgpu::util::DeviceExt;

pub const SWITCHES: [&str; 2] = ["--car-sharp-reflections", "--no-car-sharp-reflections"];
const TOGGLE: &str = "car_sharp_reflections";

/// The most pixels traced a frame, and the room of the list (`mirror_cap` stops there).
pub const CAP: u32 = 1 << 18;
const ROOM: u32 = 1 << 19;
/// Full weight to this view depth and this roughness, none past the second (m, GGX roughness).
const NEAR_M: [f32; 2] = [30.0, 45.0];
const ROUGH: [f32; 2] = [0.08, 0.13];

/// Words of `RmState` before its bins, all of them, and where the parts start.
const HEAD: usize = 32;
const BINS: usize = 64;
const COUNTS_AT: usize = 4;
const PROBE_AT: usize = 16;

/// Its own switch, or the cars' look together (`--car-full`): dark cabins without the
/// reflections in front of them read as flat black glass.
pub fn launched_in(args: &[String]) -> bool {
    crate::facade::given_switch(args, "--car-sharp-reflections", "--no-car-sharp-reflections")
        .or_else(|| crate::facade::given_switch(args, "--car-full", "--no-car-full"))
        .unwrap_or_else(|| crate::facade::last_switch(args, "--surface-optics", "--no-surface-optics"))
}

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the switch is on: what the shaders and the pipelines are built for.
pub fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() { return on; }
    // (tests) the whole run with the switch, for tests that do not name it
    #[cfg(test)]
    if std::env::var_os("EO_TEST_CAR_SHARP_REFLECTIONS").is_some() { return true; }
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| launched_in(crate::rt_gi::process_args()));
    *ON
}

/// The device refused the pass: the picture without it from then on.
static REFUSED: AtomicBool = AtomicBool::new(false);

/// Whether this frame uses it (a side of the shared engine can leave it out).
pub fn active() -> bool {
    enabled() && !REFUSED.load(Ordering::Relaxed) && crate::lab::toggle_bool(TOGGLE, true)
}

/// Added to the composite's `refl.x` (1: the glass target is there) while the target holds this
/// pass's pixels too. Without them a pixel that was glass a frame ago still has that light.
pub(crate) fn composite_flag() -> f32 {
    if active() { 1.0 } else { 0.0 }
}

/// (tests) `body` with the switch on or off.
#[cfg(test)]
pub(crate) fn with_enabled<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) { FORCED.set(self.0); }
    }
    let _restore = Restore(FORCED.replace(Some(on)));
    body()
}

/// Whether the opaque trace and the mirror rays skip their own copy this frame.
pub(super) fn skips() -> bool {
    active() && crate::lab::toggle_bool("mirror_skip", true)
}

fn view() -> u32 {
    if active() { crate::lab::toggle_u32("mirror_view", 0).min(4) } else { 0 }
}

/// The composite's debug view (2: the reflected light alone) while a view is drawn.
pub(super) fn debug(set: u32) -> u32 {
    if view() > 0 { 2 } else { set }
}

fn parts() -> (&'static str, &'static str) {
    crate::wgsl!("rt_mirror.wgsl").split_once("// rm:pass\n").expect("rt_mirror.wgsl parts")
}

const ORIGIN: &str = "let o = world + bias_n * (";
const QUERY: &str = "        let hit = rt_hit(o, l, 0.0, trace_reach);\n";

/// The opaque trace's query where the late shell test may trace again.
pub(super) const QUERY_LATE: &str = "        var hit = rt_hit(o, l, 0.0, trace_reach);\n";

/// Added to `rr.sky_flags.w` on top of `SKIP` for the late shell test.
pub(super) const LATE: f32 = 0.125;

/// Added to `rr.sky_flags.w`, whose readers ask only whether it is past a half (the glass pass).
pub(super) const SKIP: f32 = 0.25;

/// rt_reflect.wgsl's opaque trace with the skip of the ray's own copy (`SKIP` in `rr.sky_flags.w`).
pub(super) fn guard(mut body: String) -> String {
    if !enabled() { return body; }
    assert_eq!(body.matches(ORIGIN).count(), 2, "the opaque trace's origins");
    assert_eq!(body.matches(QUERY).count(), 1, "the opaque trace's query");
    body = body.replace(ORIGIN, &ORIGIN.replacen("let", "var", 1));
    const NEAR: &str = "rough < 0.3 && vd < 60.0 && gn.a > 0.5";
    let traced = if crate::ray_guards::shell_built() {
        // (`--mirror-shell-late`, `LATE` in `rr.sky_flags.w`) the ray first; the shell only for
        // one that met something within the shell's reach, traced again from past it
        format!(
            "        let rm_after = fract(rr.sky_flags.w) > 0.3 && {NEAR};\n        if (!rm_after && fract(rr.sky_flags.w) > 0.0 && {NEAR}) {{ o += l * rm_own_shell(world, n, o, l); }}\n{QUERY_LATE}        if (rm_after && hit.hit && hit.t <= RM_SHELL_REACH) {{\n            let past = rm_own_shell(world, n, o, l);\n            if (past > 0.0) {{ o += l * past; hit = rt_hit(o, l, 0.0, trace_reach); }}\n        }}\n"
        )
    } else {
        format!("        if (fract(rr.sky_flags.w) > 0.0 && {NEAR}) {{ o += l * rm_own_shell(world, n, o, l); }}\n{QUERY}")
    };
    body = body.replace(QUERY, &traced);
    body.push_str(parts().0);
    body
}

const PASS_SKIP: &str = "    if (rm.limits.w != 0u) { past = rm_own_shell(world, n, o, l); }\n    o += l * past;\n    let hit = rt_hit(o, l, 0.0, rr.fwd.w);\n";
const PASS_LATE: &str = "    if (rm.limits.w == 1u) { past = rm_own_shell(world, n, o, l); }\n    o += l * past;\n    var hit = rt_hit(o, l, 0.0, rr.fwd.w);\n    if (rm.limits.w == 2u && hit.hit && hit.t <= RM_SHELL_REACH) {\n        past = rm_own_shell(world, n, o, l);\n        if (past > 0.0) { o += l * past; hit = rt_hit(o, l, 0.0, rr.fwd.w); }\n    }\n";

/// A car's lamp is listed inside its own body (rt_dynamic_lights.rs: 2.05 m ahead of its middle,
/// 2.10 behind), and the segment to it ends 2 cm short: the body hid every car's own light from
/// what a mirror ray met. In this pass's module alone the segment ends up to 0.6 m short.
const SEGMENT_END: &str = "dist - min(0.02, 0.05 * dist)";
fn lamps_outside_their_cars(source: String) -> String {
    source.replacen(SEGMENT_END, "dist - min(0.6, 0.2 * dist)", 1)
}

/// The mirror pass's own code, after the reflection's.
pub(crate) fn pass() -> String {
    let pass = parts().1;
    if !crate::ray_guards::shell_built() { return pass.to_string(); }
    assert_eq!(pass.matches(PASS_SKIP).count(), 1, "the mirror ray's trace");
    pass.replace(PASS_SKIP, PASS_LATE)
}

/// The lacquer's reflection as the cars' receiver writes it down (look_light.wgsl): what the
/// colour holds already, and what multiplies the light a ray brings.
pub(crate) const COAT_AT: &str = "            lk_cc_w = vec3f(sky_coat * (0.04 * dfg_c.x + dfg_c.y) * coat_occ);\n            lk_cc_ind = rad_c * lk_cc_w;\n";
pub(crate) const COAT: &str = "            lk_cc_w = vec3f(sky_coat * (0.04 * dfg_c.x + dfg_c.y));\n            lk_cc_ind = rad_c * (lk_cc_w * coat_occ);\n";

/// The cars' receiver with the ambient occlusion on the environment alone. A ray finds what
/// stands in front of the paint, so its light is not darkened a second time (a door beside
/// another car kept 40 to 60 % of its reflection). Text without a traced lacquer is left alone.
pub(crate) fn coat(source: String) -> String {
    if !enabled() { return source; }
    source.replacen(COAT_AT, COAT, 1)
}

const COMPOSITE_AT: &str = "        if (fade > 0.0 && s.w > 0.0) {\n            let gc = textureLoad(rc_gb_c, p, 0);\n";
/// Where the half-resolution result has nothing here, the raster's own reflection is under it.
pub(crate) const COMPOSITE: &str = r#"        if (read_trace && !is_glass && rc_view.refl.x > 1.5) {
            let mirror = textureLoad(rc_glass_refl, p, 0);
            if (mirror.a > 0.0) {
                var under = s.v;
                if (s.w <= 0.0) {
                    under = vec4f(textureLoad(rc_gb_c, p, 0).rgb / max(textureLoad(rc_gb_d, p, 0).rgb, vec3f(1e-3)), 0.0);
                }
                s = rc_value(vec4f(mix(under.rgb, mirror.rgb, min(mirror.a, 1.0)), under.a), max(s.w, mirror.a));
            }
        }
"#;

/// The composite's source, reading the mirror rays where they are.
pub(crate) fn composite(source: String) -> String {
    if !enabled() { return source; }
    assert_eq!(source.matches(COMPOSITE_AT).count(), 1, "the composite's reflection");
    // (`--drop-replaced-light`) a composite that says what it kept takes the block that says it too
    let block = if crate::city_bins::old_light::says_what_it_kept(&source) {
        crate::city_bins::old_light::mirror_block(COMPOSITE).expect("the mirror block's read of C")
    } else {
        COMPOSITE.to_string()
    };
    source.replacen(COMPOSITE_AT, &format!("{block}{COMPOSITE_AT}"), 1)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    limits: [u32; 4],
    near: [f32; 4],
    probe: [u32; 4],
}

impl Params {
    fn now() -> Self {
        use crate::lab::{toggle_bool, toggle_u32};
        let probe = toggle_u32("mirror_probe", u32::MAX);
        Self {
            limits: [
                toggle_u32("mirror_cap", CAP).min(ROOM), view(),
                u32::from(probe != u32::MAX || toggle_bool("mirror_stats", false)),
                if !skips() { 0 } else if crate::ray_guards::shell_late() { 2 } else { 1 },
            ],
            near: [NEAR_M[0], NEAR_M[1], ROUGH[0], ROUGH[1]],
            probe: [probe & 0xffff, probe >> 16, 0, 0],
        }
    }
}

pub(super) struct Mirror {
    params: wgpu::Buffer,
    state: wgpu::Buffer,
    args: wgpu::Buffer,
    /// With the dispatch's arguments, and without them for the dispatch that reads them.
    layouts: [wgpu::BindGroupLayout; 2],
    /// measure, reach, list, dispatch, trace
    kernels: [wgpu::ComputePipeline; 5],
    read_cells: Option<std::sync::Arc<crate::rt_gi::lumen::hit_cache::Cells>>,
    bind: Mutex<Option<(wgpu::TextureView, [wgpu::BindGroup; 2])>>,
    /// The target holds a mirror frame that an inactive side has to clear.
    drawn: AtomicBool,
    counts: Counts<HEAD>,
    frames: AtomicU32,
}

impl Mirror {
    /// None without the switch, or when the device refuses it (the log says why). `source` is the
    /// composed module with `pass`.
    pub(super) fn new(d: &wgpu::Device, scene: &RtScene, frame: &wgpu::BindGroupLayout, cache: Option<&wgpu::BindGroupLayout>,
        read_cells: Option<std::sync::Arc<crate::rt_gi::lumen::hit_cache::Cells>>, source: impl FnOnce() -> String) -> Option<Self> {
        if !enabled() { return None; }
        let made = crate::pipeline_threads::checked(d, || Ok(Self::build(d, scene, frame, cache, read_cells, source())));
        REFUSED.store(made.is_err(), Ordering::Relaxed);
        match made {
            Ok(mirror) => {
                eprintln!("car-sharp-reflections: built (at most {CAP} mirror rays a frame, to {} m, roughness {}; needs --glass-rt)", NEAR_M[1], ROUGH[1]);
                Some(mirror)
            }
            Err(e) => {
                eprintln!("car-sharp-reflections: off, the cars keep the half-resolution reflection: {e:#}");
                None
            }
        }
    }

    /// What the device refuses of this goes to the caller's error scope.
    fn build(d: &wgpu::Device, scene: &RtScene, frame: &wgpu::BindGroupLayout, cache: Option<&wgpu::BindGroupLayout>,
        read_cells: Option<std::sync::Arc<crate::rt_gi::lumen::hit_cache::Cells>>, source: String) -> Self {
        use wgpu::BufferUsages as U;
        let buffer = |label, words: u64, usage| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: 4 * words, usage, mapped_at_creation: false });
        let params = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("rt-mirror"), contents: bytemuck::bytes_of(&Params::now()), usage: U::UNIFORM | U::COPY_DST });
        let state = buffer("rt-mirror-state", (HEAD + BINS) as u64 + u64::from(ROOM), U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let args = buffer("rt-mirror-args", 3, U::STORAGE | U::INDIRECT);
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let held = |ty| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None };
        let store = wgpu::BufferBindingType::Storage { read_only: false };
        let entries = [
            entry(4, wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: super::RESULT_FORMAT, view_dimension: wgpu::TextureViewDimension::D2 }),
            entry(20, held(wgpu::BufferBindingType::Uniform)),
            entry(21, held(store)),
            entry(22, held(store)),
        ];
        // (`--one-light-cache` bit 4) the gather's cells, in both
        let layouts = [&entries[..], &entries[..3]].map(|entries| {
            let mut entries = entries.to_vec();
            if read_cells.is_some() {
                entries.extend([31, 32].map(crate::rt_gi::lumen::hit_cache::lookup_entry));
            }
            d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("rt-mirror-bgl"), entries: &entries })
        });
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("rt_mirror.wgsl"), source: wgpu::ShaderSource::Wgsl(lamps_outside_their_cars(source).into()) });
        let kernels = [("rm_measure", 0), ("rm_reach", 0), ("rm_list", 0), ("rm_dispatch", 0), ("rm_trace", 1)].map(|(name, own): (&str, usize)| {
            let mut groups = vec![Some(scene.bind_group_layout()), Some(frame), Some(&layouts[own])];
            if let Some(cache) = cache { groups.push(Some(cache)); }
            let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(name), bind_group_layouts: &groups, immediate_size: 0 });
            d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(name), layout: Some(&layout), module: &module, entry_point: Some(name), compilation_options: Default::default(), cache: None })
        });
        Self { params, state, args, layouts, kernels, read_cells, bind: Mutex::new(None), drawn: AtomicBool::new(false), counts: Counts::new(d), frames: AtomicU32::new(0) }
    }

    /// Before the pass of `dispatch`. Whether there is anything to dispatch: this frame's rays,
    /// or once after them an empty list, which clears the target.
    pub(super) fn begin(&self, enc: &mut wgpu::CommandEncoder, queue: &wgpu::Queue) -> bool {
        let on = active();
        if !self.drawn.swap(on, Ordering::Relaxed) && !on { return false; }
        let mut params = Params::now();
        if !on { params.near[3] = 0.0; }
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        enc.clear_buffer(&self.state, 0, Some(4 * (HEAD + BINS) as u64));
        true
    }

    /// The five kernels, with groups 0, 1 and 3 already set, over the active size.
    pub(super) fn dispatch(&self, d: &wgpu::Device, pass: &mut wgpu::ComputePass<'_>, target: &wgpu::TextureView, size: (u32, u32)) {
        let mut bind = self.bind.lock().unwrap();
        if bind.as_ref().is_none_or(|(view, _)| view != target) {
            let entries = [
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(target) },
                wgpu::BindGroupEntry { binding: 20, resource: self.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 21, resource: self.state.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 22, resource: self.args.as_entire_binding() },
            ];
            let groups = [0, 1].map(|i: usize| {
                let mut entries = entries[..4 - i].to_vec();
                if let Some(c) = &self.read_cells {
                    let (held, tags) = c.lookup();
                    entries.push(wgpu::BindGroupEntry { binding: 31, resource: held.as_entire_binding() });
                    entries.push(wgpu::BindGroupEntry { binding: 32, resource: tags.as_entire_binding() });
                }
                d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("rt-mirror-bg"), layout: &self.layouts[i], entries: &entries })
            });
            *bind = Some((target.clone(), groups));
        }
        let [listing, tracing] = &bind.as_ref().unwrap().1;
        let [measure, reach, list, dispatch, trace] = &self.kernels;
        pass.set_bind_group(2, listing, &[]);
        for (kernel, x, y) in [(measure, size.0.div_ceil(16), size.1.div_ceil(16)), (reach, 1, 1), (list, size.0.div_ceil(8), size.1.div_ceil(8)), (dispatch, 1, 1)] {
            pass.set_pipeline(kernel);
            pass.dispatch_workgroups(x, y, 1);
        }
        pass.set_pipeline(trace);
        pass.set_bind_group(2, tracing, &[]);
        pass.dispatch_workgroups_indirect(&self.args, 0);
    }

    /// After the pass: a recent frame's counts, in the log while a side asks for them.
    pub(super) fn observe(&self, enc: &mut wgpu::CommandEncoder) {
        let asked = Params::now().limits[2] != 0 && active();
        if !asked { return; }
        let seen = self.counts.read(enc, &self.state, |_| {});
        if self.frames.fetch_add(1, Ordering::Relaxed) % 16 == 8 && let Some(words) = seen {
            eprintln!("{}", report(&words));
        }
    }
}

/// One frame's `RmState` head as a line of the log, and the probed pixel's as another.
fn report(w: &[u32; HEAD]) -> String {
    const KINDS: [&str; 9] = ["sky", "street", "facade", "foliage", "person", "car", "glass", "water", "other"];
    let f = |i: usize| f32::from_bits(w[i]);
    let counts = &w[COUNTS_AT..PROBE_AT];
    let traced: u32 = counts[..9].iter().sum();
    let share = |n: u32| 100.0 * f64::from(n) / f64::from(traced.max(1));
    let met: Vec<String> = KINDS.iter().zip(counts).map(|(k, &n)| format!("{k} {:.1}%", share(n))).collect();
    let mut s = format!(
        "rt-mirror: {traced} rays of {} eligible, listed {}, to {:.1} m; own copy skipped {:.2}%, near black {:.2}%, hit under 1 m {:.2}%; {}",
        w[2], w[0], f(1), share(counts[9]), share(counts[10]), share(counts[11]), met.join(", ")
    );
    let p = PROBE_AT;
    if w[p] == 1 {
        s += &format!(
            "\nrt-mirror probe: {} at {:.2} m (skipped {:.3} m), light [{:.4}, {:.4}, {:.4}], albedo [{:.3}, {:.3}, {:.3}], flags {:#x}, toward [{:.3}, {:.3}, {:.3}]; surface at {:.2} m, roughness {:.3}",
            KINDS.get(w[p + 1] as usize).unwrap_or(&"?"), f(p + 2), f(p + 3), f(p + 4), f(p + 5), f(p + 6), f(p + 8), f(p + 9), f(p + 10), w[p + 7],
            f(p + 12), f(p + 13), f(p + 14), f(p + 15), f(p + 11)
        );
    }
    s
}

#[cfg(test)]
#[path = "rt_mirror_tests.rs"]
mod tests;
