//! `--lumen-hit-cache`: the light that leaves the hits of the two Lumen ray
//! passes, held in cells of the world (hit_cache.wgsl). In place of the waves'
//! one shade kernel (waves.rs) it runs five, cut from the same text: find each
//! stored hit's cell, pick the rays to be lit in full, light those hits and
//! those misses, and finish every ray with its own light or its cell's. A hit
//! that is lit is lit as before, and the gather after it is the same. The
//! picture changes a little, because a ray takes its cell's mean for the light
//! at its own hit.
use super::speed::Experiment;
use super::waves::{self, Shared, buffer, layout, once};
use crate::rt_waves::{split_query, swap};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use wgpu::util::DeviceExt;

const SLOTS: u32 = 28;
const LIST: u32 = 29;
const GROUPS: u32 = 30;
const CELLS: u32 = 31;
const TAGS: u32 = 32;
const CLAIMS: u32 = 33;
const USED: u32 = 34;
/// `LH_CELLS` and `LH_SWEEPS`.
const CELL_COUNT: u32 = 524_288;
const SWEEPS: u32 = 16;

// ---- the kernels' text ----

/// Where a shade kernel begins to gather a ray's light.
const LIGHT: &str = "    var l = vec3<f32>(0.0);\n";
/// Its stored screen answer (waves.rs), where the launch has one.
const SCREEN: &str = "    if (lp_r.rec.hit.x == RT_REC_SCREEN) {\n";
/// Its block for a ray that walked the structure.
const LIT: &str = "    if (need_hw) {\n        let h = ";
/// The hit's whole light is in `l` before this. With `--enclosed-light` the
/// rays that leave a room follow in an `else`.
const HIT_LIT: &str = "            open = 0.0;\n        }";

/// A part of hit_cache.wgsl. The unnamed one is in every module.
fn part(name: &str) -> &'static str {
    let text = crate::wgsl!("hit_cache.wgsl");
    let from = if name.is_empty() {
        text
    } else {
        text.split_once(&format!("// hit:{name}\n")).expect("hit cache part").1
    };
    from.split_once("// hit:").map_or(from, |(part, _)| part)
}

/// The end of the block whose first line begins at `from`.
fn block_end(source: &str, from: usize) -> usize {
    let (mut at, mut depth) = (from, 0i32);
    for line in source[from..].split_inclusive('\n') {
        let code = line.split_once("//").map_or(line, |(code, _)| code);
        depth += code.matches('{').count() as i32 - code.matches('}').count() as i32;
        at += line.len();
        if depth == 0 { return at; }
    }
    panic!("hit cache block has no end");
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
        let mut s = self.module(s, &tail, &["", "place", self.pick]);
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
        }
        s.push_str(&format!("    lh_keep({}, l, open, lf_hit);\n{}}}\n", self.at, self.close));
        self.module(s, &tail, &["", "light"])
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

    /// Each kernel's name, layout, entry and source, in the order they run.
    pub(crate) fn kernels(&self, source: &str) -> Vec<(&'static str, usize, &'static str, String)> {
        let find = self.find(source);
        let mut all = vec![
            ("find", 0, "lh_find_rays", find.clone()),
            ("pick", 0, "lh_pick_rays", find.clone()),
            ("light", 1, "lh_light_rays", self.light(source, false)),
            ("miss", 1, "lh_light_rays", self.light(source, true)),
            ("finish", 1, self.shade.1, self.finish(source)),
        ];
        if self.sweeps { all.push(("sweep", 0, "lh_sweep", find)); }
        all
    }
}

// ---- pipelines and buffers ----

/// The cells, which both sets of rays fill and read.
pub(crate) struct Cells {
    experiment: Experiment,
    tags: wgpu::Buffer,
    claims: wgpu::Buffer,
    used: wgpu::Buffer,
    cells: wgpu::Buffer,
    /// The last frame that used them.
    last: AtomicU32,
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
            cells: words("Lumen hit cells", 16),
            last: AtomicU32::new(0),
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
        }
    }
}

/// The kernels between a set's stored rays and its gather.
pub(crate) struct Kernels {
    name: &'static str,
    cells: Arc<Cells>,
    /// Of the kernels that place rays, and of those that light and finish
    /// them, which may not bind the arguments of their own dispatch.
    layouts: [wgpu::BindGroupLayout; 2],
    /// Find, pick, light, miss, finish.
    pipelines: [wgpu::ComputePipeline; 5],
    sweep: Option<wgpu::ComputePipeline>,
    reads: AtomicU64,
}

/// A set's own buffers.
pub(crate) struct Targets {
    rays: u64,
    list: wgpu::Buffer,
    groups: wgpu::Buffer,
    reset: wgpu::Buffer,
    /// Per parity of the outputs, of both layouts.
    bind: Vec<[wgpu::BindGroup; 2]>,
    readback: wgpu::Buffer,
    pending: Arc<AtomicBool>,
    seen: Arc<Mutex<Option<[u32; 2]>>>,
}

impl Targets {
    /// Encode before the pass of `Kernels::dispatch`.
    pub(crate) fn reset(&self, enc: &mut wgpu::CommandEncoder) {
        enc.copy_buffer_to_buffer(&self.reset, 0, &self.groups, 0, 24);
        enc.clear_buffer(&self.list, 0, Some(8));
    }
}

impl Kernels {
    /// `own` are the buffers of the set's rays, which every kernel binds.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(d: &wgpu::Device, shared: &Shared<'_>, cells: &Arc<Cells>, rays: &Rays,
        outputs: &[wgpu::BindGroupLayoutEntry], own: &[u32], source: &str) -> Self {
        let layouts = [&[SLOTS, LIST, GROUPS, CELLS, TAGS, CLAIMS, USED][..], &[SLOTS, LIST, CELLS]]
            .map(|more| layout(d, outputs, &[own, more].concat()));
        let mut pipelines: Vec<_> = rays.kernels(source).into_iter()
            .map(|(kernel, stage, entry, source)| {
                shared.pipeline(d, &layouts[stage], &format!("{}-hit-{kernel}", rays.name), entry, &source)
            })
            .collect();
        let sweep = rays.sweeps.then(|| pipelines.pop()).flatten();
        let pipelines = pipelines.try_into().unwrap_or_else(|_| unreachable!("five kernels"));
        Self { name: rays.name, cells: cells.clone(), layouts, pipelines, sweep, reads: Default::default() }
    }

    pub(crate) fn active(&self) -> bool { self.cells.active() }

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
        Targets {
            rays, list, groups, reset, bind,
            readback: buffer(d, "Lumen lit rays read back", 8, U::COPY_DST | U::MAP_READ),
            pending: Default::default(), seen: Default::default(),
        }
    }

    /// Every kernel after the one that traced the rays, with groups 0, 1 and 3
    /// already set. `rays` holds the groups that the set's rays take.
    pub(crate) fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, t: &Targets, parity: usize, rays: &wgpu::Buffer) {
        let [place, light] = &t.bind[parity];
        let [find, pick, hits, misses, finish] = &self.pipelines;
        pass.set_bind_group(2, place, &[]);
        if let Some(sweep) = &self.sweep {
            pass.set_pipeline(sweep);
            pass.dispatch_workgroups(CELL_COUNT / SWEEPS / 64, 1, 1);
        }
        for kernel in [find, pick] {
            pass.set_pipeline(kernel);
            pass.dispatch_workgroups_indirect(rays, 0);
        }
        pass.set_bind_group(2, light, &[]);
        for (kernel, groups, offset) in [(hits, &t.groups, 0), (misses, &t.groups, 12), (finish, rays, 0)] {
            pass.set_pipeline(kernel);
            pass.dispatch_workgroups_indirect(groups, offset);
        }
    }

    /// The hits and misses of a recent frame that were lit in full, read back
    /// without waiting and logged now and then.
    pub(crate) fn observe(&self, enc: &mut wgpu::CommandEncoder, t: &Targets) -> Option<[u32; 2]> {
        let last = *t.seen.lock().unwrap();
        if !t.pending.swap(true, Ordering::AcqRel) {
            enc.copy_buffer_to_buffer(&t.list, 0, &t.readback, 0, 8);
            let (buffer, pending, seen) = (t.readback.clone(), t.pending.clone(), t.seen.clone());
            enc.map_buffer_on_submit(&t.readback, wgpu::MapMode::Read, .., move |result| {
                if result.is_ok() {
                    if let Ok(bytes) = buffer.slice(..).get_mapped_range() {
                        let word = |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
                        *seen.lock().unwrap() = Some([word(0), word(4)]);
                    }
                    buffer.unmap();
                }
                pending.store(false, Ordering::Release);
            });
            if let (1, Some([hits, misses])) = (self.reads.fetch_add(1, Ordering::Relaxed) % 128, last) {
                eprintln!("{} hit cache: {hits} hits and {misses} misses lit in full, room for {} rays", self.name, t.rays);
            }
        }
        last
    }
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
