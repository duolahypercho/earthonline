//! `--lumen-hit-cache`: the light that leaves the hits of the two Lumen ray
//! passes, held in cells of the world (hit_cache.wgsl). In place of the waves'
//! one shade kernel (waves.rs) it runs five, cut from the same text: find each
//! stored hit's cell, pick the rays to be lit in full, light those hits and
//! those misses, and finish every ray with its own light or its cell's. A hit
//! that is lit is lit as before, and the gather after it is the same. The
//! picture changes a little, because a ray takes its cell's mean for the light
//! at its own hit.
use super::speed::Experiment;
use super::waves::{self, Shared, block_end, buffer, layout, once};
use super::wide;
use crate::rt_waves::{Counts, split_query, swap};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use wgpu::util::DeviceExt;

const SLOTS: u32 = 28;
const LIST: u32 = 29;
const GROUPS: u32 = 30;
const CELLS: u32 = 31;
const TAGS: u32 = 32;
const CLAIMS: u32 = 33;
const USED: u32 = 34;
/// `LH_CELLS` and `LH_SWEEPS`.
const CELL_COUNT: u32 = 2_097_152;
const SWEEPS: u32 = 16;

// ---- the kernels' text ----

/// A kernel's name, layout, entry and source.
pub(crate) type Kernel = (&'static str, usize, &'static str, String);
/// The layout of the kernels that place rays, and that of the kernels that
/// light and finish them, which may not bind the arguments of their own
/// dispatch.
pub(crate) const PLACE: usize = 0;
pub(crate) const SHADE: usize = 1;

/// Where a shade kernel begins to gather a ray's light.
const LIGHT: &str = "    var l = vec3<f32>(0.0);\n";
/// Its stored screen answer (waves.rs), where the launch has one.
const SCREEN: &str = "    if (lp_r.rec.hit.x == RT_REC_SCREEN) {\n";
/// Its block for a ray that walked the structure.
const LIT: &str = "    if (need_hw) {\n        let h = ";
/// The hit's whole light is in `l` before this. With `--enclosed-light` the
/// rays that leave a room follow in an `else`.
const HIT_LIT: &str = "            open = 0.0;\n        }";
/// What the world cache sends to a hit, and the sky that a hit takes where it
/// sends nothing. The cells hold the first with its coverage already in it, so
/// they do without the second, which play's launch does not have either.
const BOUNCE: &str = "let rc_mb = rc_sample_irradiance(rc_hit_p, h.n, -d);";
const NO_SKY: &str = "let hit_sky_eff = 0.0;";

/// A part of hit_cache.wgsl. The unnamed one is in every module.
pub(crate) fn part(name: &str) -> &'static str {
    let text = crate::wgsl!("hit_cache.wgsl");
    let from = if name.is_empty() {
        text
    } else {
        text.split_once(&format!("// hit:{name}\n")).expect("hit cache part").1
    };
    from.split_once("// hit:").map_or(from, |(part, _)| part)
}

/// A set of stored rays, as its kernels name them.
pub(crate) struct Rays {
    name: &'static str,
    /// The ray's index under the headers below.
    at: &'static str,
    /// The kernel with its stored hit under a header, and the module after it.
    stored: fn(&str, &str) -> (String, String),
    /// The waves' shade kernel and its entry.
    shade: (fn(&str) -> String, &'static str),
    /// The header of `lh_find_rays`, over every ray of the set.
    each: &'static str,
    /// The names a kernel over `lh_list` takes from the ray `lh_at`.
    listed: &'static str,
    /// What closes the blocks round the light, besides the function's.
    close: &'static str,
    /// More declarations, and the part that picks the rays.
    declarations: fn() -> &'static str,
    pick: &'static str,
    /// Whether this set, the first of a frame, also sweeps the cells.
    sweeps: bool,
}

pub(crate) static PROBES: Rays = Rays {
    name: "lumen-probe",
    at: "lp_ray_index(gid.xy)",
    stored: waves::stored_probe,
    shade: (waves::probe_shade, "rt_wave_shade"),
    each: "@compute @workgroup_size(8, 8)
fn lh_find_rays(@builtin(workgroup_id) lp_group: vec3<u32>, @builtin(local_invocation_id) lp_local_id: vec3<u32>) {
    let listed = lp_probes.items[lp_group.x];
    let tile = vec2u(listed & 0xffffu, listed >> 16u);
    let gid = vec3u(tile * 8u + lp_local_id.xy, 0u);
",
    listed: "    let lh_wide = lp_grid(rt.size.zw).x * 8u;
    let gid = vec3u(lh_at % lh_wide, lh_at / lh_wide, 0u);
    let tile = gid.xy / 8u;
",
    close: "",
    declarations: waves::probe_declarations,
    pick: "probe-pick",
    sweeps: true,
};

/// (`--lumen-adaptive-probes`) the probes' kernels again, under their own name.
/// The uniform probes already swept the cells this frame.
pub(crate) static ADAPTIVE_PROBES: Rays = Rays { name: "lumen-adaptive", sweeps: false, ..PROBES };

pub(crate) static RECEIVERS: Rays = Rays {
    name: "lumen-list",
    at: "lp_item",
    stored: waves::stored_proposal,
    shade: (waves::fallback_shade, "rt_wave_shade_rays"),
    each: "@compute @workgroup_size(64)
fn lh_find_rays(@builtin(global_invocation_id) item: vec3<u32>) {
    let lp_item = item.x;
    if (lp_item >= 8u * atomicLoad(&lp_list.count)) { return; }
    let listed = lp_list.items[lp_item / 8u];
    let lp_k = lp_item % 8u;
",
    listed: "    let lp_item = lh_at;
    let listed = lp_list.items[lp_item / 8u];
    let lp_k = lp_item % 8u;
",
    close: "    }\n",
    declarations: || "",
    pick: "list-pick",
    sweeps: false,
};

impl Rays {
    fn module(&self, mut s: String, tail: &str, parts: &[&str]) -> String {
        for text in [tail, waves::ray_declarations(), (self.declarations)()] { s.push_str(text); }
        for name in parts { s.push_str(part(name)); }
        split_query(s)
    }

    /// Entries `lh_find_rays`, `lh_pick_rays` and `lh_sweep`.
    fn find(&self, source: &str) -> String {
        let (mut s, tail) = (self.stored)(source, self.each);
        let header = once(&s, self.each);
        s.truncate(header + s[header..].find(LIGHT).expect("a ray's light"));
        s.push_str(&format!("    lh_find({0}, o, lp_rays[{0}].dir.xyz);\n}}\n", self.at));
        #[allow(unused_mut)]
        let mut s = self.module(s, &tail, &["", "gather", "place", "find", self.pick]);
        #[cfg(test)]
        if test_mode() == Some(TestMode::AllInFull) {
            swap(&mut s, "    // lh:all-in-full\n", "    if (true) { return; }\n");
        }
        s
    }

    /// Entry `lh_light_rays`: the listed hits, or the listed misses.
    fn light(&self, source: &str, misses: bool) -> String {
        let (count, at) = if misses {
            ("misses", "arrayLength(&lh_list.items) - 1u - lh_item.x")
        } else {
            ("hits", "lh_item.x")
        };
        let header = format!(
            "@compute @workgroup_size(64)
fn lh_light_rays(@builtin(global_invocation_id) lh_item: vec3<u32>) {{
    if (lh_item.x >= atomicLoad(&lh_list.{count})) {{ return; }}
    let lh_at = lh_list.items[{at}];
{}",
            self.listed
        );
        let (mut s, tail) = (self.stored)(source, &header);
        let end = block_end(&s, once(&s, LIT));
        s.truncate(end);
        if misses {
            const QUERY: &str = "let h = rt_hit_shade(";
            let from = once(&s, QUERY);
            let to = from + s[from..].find(";\n").expect("query end");
            s.replace_range(from..to, "let h = lh_missed(rt.fwd.w)");
        } else {
            swap(&mut s, HIT_LIT, &format!("            lh_learn({}, h, l);\n{HIT_LIT}", self.at));
            if s.contains(NO_SKY) {
                swap(&mut s, BOUNCE, &format!("let rc_mb = lh_bounce({}, rc_hit_p, h.n, -d);", self.at));
            }
        }
        s.push_str(&format!("    lh_keep({}, l, open, lf_hit);\n{}}}\n", self.at, self.close));
        self.module(s, &tail, &["", "gather", "light"])
    }

    /// The waves' shade kernel with each ray's light looked up.
    fn finish(&self, source: &str) -> String {
        let mut s = (self.shade.0)(source);
        let lit = once(&s, LIT);
        let from = if s.contains(SCREEN) { once(&s, SCREEN) } else { lit };
        let end = block_end(&s, lit);
        s.replace_range(
            from..end,
            &format!(
                "    let lh = lh_answer({});
    l = lh.light;
    open = lh.open;
    lf_hit = lh.hit;
",
                self.at
            ),
        );
        for name in ["", "finish"] { s.push_str(part(name)); }
        s
    }

    /// In the order they run, but for the sweep, which is last.
    pub(crate) fn kernels(&self, source: &str) -> Vec<Kernel> {
        let find = self.find(source);
        let mut all = vec![
            ("find", PLACE, "lh_find_rays", find.clone()),
            ("pick", PLACE, "lh_pick_rays", find.clone()),
            ("light", SHADE, "lh_light_rays", self.light(source, false)),
            ("miss", SHADE, "lh_light_rays", self.light(source, true)),
            ("finish", SHADE, self.shade.1, self.finish(source)),
        ];
        if self.sweeps { all.push(("sweep", PLACE, "lh_sweep", find)); }
        all
    }
}

// ---- pipelines and buffers ----

/// The cells, which every set of rays fills and reads.
pub(crate) struct Cells {
    experiment: Experiment,
    tags: wgpu::Buffer,
    claims: wgpu::Buffer,
    used: wgpu::Buffer,
    cells: wgpu::Buffer,
    /// The last frame that used them.
    last: AtomicU32,
    /// Whether `begin` is encoded and no later pass asked yet.
    begun: AtomicBool,
}

impl Cells {
    /// None where the launch does not name the cache or its passes lack what it
    /// is cut from: the waves and the light field's sky.
    pub(crate) fn new(d: &wgpu::Device) -> Option<Arc<Self>> {
        let experiment = Experiment::hit_cache();
        if !(experiment.build() && crate::rt_waves::build() && crate::look::shader_features().light_field) {
            return None;
        }
        let words = |label, each: u64| {
            buffer(d, label, each * u64::from(CELL_COUNT), wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC)
        };
        Some(Arc::new(Self {
            experiment,
            tags: words("Lumen hit cell tags", 4),
            claims: words("Lumen hit cell claims", 4),
            used: words("Lumen hit cell use", 4),
            cells: words("Lumen hit cells", 32),
            last: AtomicU32::new(0),
            begun: AtomicBool::new(false),
        }))
    }

    pub(crate) fn active(&self) -> bool { self.experiment.active() }

    /// Encode once a frame, before the first pass that uses the cells. They
    /// start empty after a cut or a frame without them.
    pub(crate) fn begin(&self, enc: &mut wgpu::CommandEncoder, frame: u32) {
        enc.clear_buffer(&self.claims, 0, None);
        if self.last.swap(frame, Ordering::Relaxed).wrapping_add(1) != frame || frame == 1 {
            enc.clear_buffer(&self.tags, 0, None);
            enc.clear_buffer(&self.cells, 0, None);
            crate::cache_log::note("hit_cells", if frame == 1 { "first frame" } else { "frame gap" }, u64::from(CELL_COUNT));
        }
        self.begun.store(true, Ordering::Relaxed);
    }

    /// The frame that `begin` was encoded for, once: a pass after the gather
    /// that also uses the cells asks here.
    pub(crate) fn begun(&self) -> Option<u32> {
        self.begun.swap(false, Ordering::Relaxed).then(|| self.last.load(Ordering::Relaxed))
    }
}

/// The kernels between a set's stored rays and its gather.
pub(crate) struct Kernels {
    name: &'static str,
    cells: Arc<Cells>,
    layouts: [wgpu::BindGroupLayout; 2],
    /// Of a pipeline over each of them, for `widened`.
    pipeline_layouts: [wgpu::PipelineLayout; 2],
    /// Each with its layout.
    pipelines: Vec<(usize, wgpu::ComputePipeline)>,
    /// (tests) the mode these texts were built in, for `widened`, which
    /// builds after that scope has ended.
    #[cfg(test)]
    mode: Option<TestMode>,
}

/// A set's own buffers.
pub(crate) struct Targets {
    rays: u64,
    list: wgpu::Buffer,
    groups: wgpu::Buffer,
    reset: wgpu::Buffer,
    /// Per parity of the outputs, of both layouts.
    bind: Vec<[wgpu::BindGroup; 2]>,
    lit: Counts<2>,
}

impl Targets {
    /// The groups over the listed hits, and 12 bytes on over the misses.
    pub(crate) fn groups(&self) -> &wgpu::Buffer { &self.groups }

    /// Encode before the pass of `Kernels::dispatch`.
    pub(crate) fn reset(&self, enc: &mut wgpu::CommandEncoder) {
        enc.copy_buffer_to_buffer(&self.reset, 0, &self.groups, 0, 24);
        enc.clear_buffer(&self.list, 0, Some(8));
    }
}

impl Kernels {
    /// `own` are the buffers of the set's rays, which every kernel binds.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(d: &wgpu::Device, shared: &Shared<'_>, cells: &Arc<Cells>, name: &'static str,
        outputs: &[wgpu::BindGroupLayoutEntry], own: &[u32], kernels: Vec<Kernel>) -> Self {
        let layouts = [&[SLOTS, LIST, GROUPS, CELLS, TAGS, CLAIMS, USED][..], &[SLOTS, LIST, CELLS]]
            .map(|more| layout(d, outputs, &[own, more].concat()));
        let pipeline_layouts = std::array::from_fn(|i| shared.pipeline_layout(d, &layouts[i], name));
        let pipelines = kernels.into_iter()
            .map(|(kernel, stage, entry, source)| {
                (stage, waves::pipeline_of(d, &pipeline_layouts[stage], &format!("{name}-hit-{kernel}"), entry, &source))
            })
            .collect();
        Self { name, cells: cells.clone(), layouts, pipeline_layouts, pipelines, #[cfg(test)] mode: test_mode() }
    }

    /// These kernels from `source`, `width` groups to a row (wide.rs). They run
    /// over the same buffers and bind groups.
    pub(crate) fn widened(&self, d: &wgpu::Device, rays: &Rays, source: &str, width: u32) -> Self {
        let texts = || rays.kernels(source);
        #[cfg(not(test))]
        let texts = texts();
        #[cfg(test)]
        let texts = match self.mode {
            Some(mode) => with_test_mode(mode, texts),
            None => texts(),
        };
        let pipelines = texts.into_iter()
            .map(|(kernel, stage, entry, text)| {
                (stage, waves::pipeline_of(d, &self.pipeline_layouts[stage], &format!("{}-hit-{kernel}", self.name),
                    entry, &wide::source(&text, width)))
            })
            .collect();
        Self { name: self.name, cells: self.cells.clone(), layouts: self.layouts.clone(),
            pipeline_layouts: self.pipeline_layouts.clone(), pipelines, #[cfg(test)] mode: self.mode }
    }

    /// One of the gather's two sets of rays.
    pub(crate) fn of(d: &wgpu::Device, shared: &Shared<'_>, cells: &Arc<Cells>, rays: &Rays,
        outputs: &[wgpu::BindGroupLayoutEntry], own: &[u32], source: &str) -> Self {
        Self::new(d, shared, cells, rays.name, outputs, own, rays.kernels(source))
    }

    pub(crate) fn active(&self) -> bool { self.cells.active() }

    pub(crate) fn cells(&self) -> &Cells { &self.cells }

    /// Room to list every one of `rays`. `own` are the outputs and the rays'
    /// buffers per parity.
    pub(crate) fn targets(&self, d: &wgpu::Device, rays: u64, own: &[Vec<wgpu::BindGroupEntry<'_>>]) -> Targets {
        use wgpu::BufferUsages as U;
        let slots = buffer(d, "Lumen hit slots", 4 * rays, U::STORAGE | U::COPY_SRC);
        let list = buffer(d, "Lumen lit rays", 8 + 4 * rays, U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let groups = buffer(d, "Lumen lit groups", 24, U::STORAGE | U::INDIRECT | U::COPY_DST);
        let reset = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Lumen lit groups reset"),
            contents: bytemuck::cast_slice(&[0u32, 1, 1, 0, 1, 1]),
            usage: U::COPY_SRC,
        });
        let c = &self.cells;
        let light = [(SLOTS, &slots), (LIST, &list), (CELLS, &c.cells)];
        let place = [(GROUPS, &groups), (TAGS, &c.tags), (CLAIMS, &c.claims), (USED, &c.used)];
        let bind = own.iter().map(|own| {
            [0, 1].map(|stage: usize| {
                let mut entries = own.clone();
                entries.extend(light.iter().chain(place.iter().filter(|_| stage == 0)).map(|(binding, buffer)| {
                    wgpu::BindGroupEntry { binding: *binding, resource: buffer.as_entire_binding() }
                }));
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Lumen hit cache"),
                    layout: &self.layouts[stage],
                    entries: &entries,
                })
            })
        }).collect();
        Targets { rays, list, groups, reset, bind, lit: Counts::new(d) }
    }

    /// Every kernel after the one that traced the rays, with groups 0, 1 and 3
    /// already set. `rays` holds the groups that the set's rays take.
    pub(crate) fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, t: &Targets, parity: usize, rays: &wgpu::Buffer) {
        const SWEEP: usize = 5;
        if self.pipelines.len() > SWEEP {
            self.set(pass, t, parity, SWEEP);
            pass.dispatch_workgroups(CELL_COUNT / SWEEPS / 64, 1, 1);
        }
        self.run(pass, t, parity, [(rays, 0), (rays, 0), (&t.groups, 0), (&t.groups, 12), (rays, 0)]);
    }

    fn set(&self, pass: &mut wgpu::ComputePass<'_>, t: &Targets, parity: usize, kernel: usize) {
        let (stage, pipeline) = &self.pipelines[kernel];
        pass.set_bind_group(2, &t.bind[parity][*stage], &[]);
        pass.set_pipeline(pipeline);
    }

    /// The first `N` kernels, each over the groups that a buffer holds at a place.
    pub(crate) fn run<const N: usize>(&self, pass: &mut wgpu::ComputePass<'_>, t: &Targets, parity: usize,
        groups: [(&wgpu::Buffer, u64); N]) {
        for (kernel, (groups, offset)) in groups.into_iter().enumerate() {
            self.set(pass, t, parity, kernel);
            pass.dispatch_workgroups_indirect(groups, offset);
        }
    }

    /// The hits and misses of a recent frame that were lit in full, read back
    /// without waiting and logged now and then.
    pub(crate) fn observe(&self, enc: &mut wgpu::CommandEncoder, t: &Targets) -> Option<[u32; 2]> {
        t.lit.read(enc, &t.list, |[hits, misses]| {
            eprintln!("{} hit cache: {hits} hits and {misses} misses lit in full, room for {} rays", self.name, t.rays);
        })
    }
}

#[cfg(test)]
impl Targets {
    /// How many hits and misses are to be lit in full, and their rays.
    pub(crate) fn list(&self) -> &wgpu::Buffer { &self.list }
}

#[cfg(test)]
impl Cells {
    /// The tags and the cells.
    pub(crate) fn table(&self) -> [&wgpu::Buffer; 2] { [&self.tags, &self.cells] }
}

/// (tests) What the cache does inside a test's body.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum TestMode {
    Cells,
    /// Every hit is lit in full, so the result is the waves'.
    AllInFull,
}

#[cfg(test)]
thread_local! {
    static MODE: std::cell::Cell<Option<TestMode>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn test_mode() -> Option<TestMode> { MODE.with(std::cell::Cell::get) }

#[cfg(test)]
pub(crate) fn with_test_mode<R>(mode: TestMode, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<TestMode>);
    impl Drop for Restore {
        fn drop(&mut self) { MODE.with(|s| s.set(self.0)); }
    }
    let _restore = Restore(MODE.with(|s| s.replace(Some(mode))));
    body()
}
