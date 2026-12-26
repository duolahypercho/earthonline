//! `--reflect-waves`: the opaque receivers' reflection rays in stages. The
//! first kernel samples the lobe, asks the screen, walks the structure and
//! stores each committed intersection; two more light what was hit and what was
//! missed. Water, lakes and glass keep the one kernel, over a list of their own.
//! Every kernel is the text of `rr_trace`, so the rays, their light and the
//! targets stay the same.
use super::hit_cache::{self, Cache};
use crate::lab::{leaves_out, part};
use crate::rt_gi::lumen::speed::Experiment;
use crate::rt_gi::lumen::waves::{Shared, block_end, buffer, function_end, layout, once, ray_bytes};
use crate::rt_waves::{Counts, split_query, swap};
use wgpu::util::DeviceExt;

pub(super) const LIST: u32 = 22;
const GROUPS: u32 = 23;
pub(super) const RAYS: u32 = 24;
pub(super) const MATRICES: u32 = 25;
const REST: u32 = 26;

const ENTRY: &str = "@compute @workgroup_size(8, 8)\nfn rr_trace(@builtin(global_invocation_id) gid: vec3<u32>) {\n";
/// The same over a list.
pub(super) const LISTED: &str = "@compute @workgroup_size(64)\nfn rr_trace(@builtin(global_invocation_id) rw_item: vec3<u32>) {\n";
const CLEAR: &str = "    textureStore(lr_write, hp, vec4f(0.));\n";
const OPAQUE: &str = "    let lumen_opaque = gc.a >= 0. && gn.a < RR_GLASS_ALPHA;\n";
const SAMPLE: &str = "        ray = lr_ray(v, n, rough, gid.xy);\n";
/// The block that keeps the sample for the resolve and asks the screen.
const KEPT: &str = "    if (lumen_opaque) {\n        textureStore(lr_write, hp, ray);\n";
pub(super) const QUERY: &str = "        let hit = rt_hit(o, l, 0.0, trace_reach);\n";

/// The traced line of this text: `var` where the late shell test may trace again (rt_mirror.rs).
pub(super) fn query(source: &str) -> &'static str {
    if source.contains(super::mirror::QUERY_LATE) { super::mirror::QUERY_LATE } else { QUERY }
}

/// The parts of waves.wgsl that every kernel has, that the ray kernel adds and
/// that the lighting kernels add.
pub(super) fn parts() -> [&'static str; 3] {
    let (common, more) = crate::wgsl!("waves.wgsl").split_once("// wave:rays\n").expect("reflection wave parts");
    let (rays, light) = more.split_once("// wave:light\n").expect("reflection wave parts");
    [common, rays, light]
}

/// The kernel over the 8x8 tiles that stores the opaque receivers' rays and
/// lists the others.
fn rays(source: &str) -> String {
    let mut s = source.to_owned();
    swap(&mut s, OPAQUE, "    if (!(gc.a >= 0. && gn.a < RR_GLASS_ALPHA)) { rw_leave(gid.xy); return; }\n    let lumen_opaque = true;\n");
    let from = once(&s, query(source));
    let end = function_end(&s, ENTRY);
    s.replace_range(from..end, "        rw_keep(gid.xy, o, l, trace_reach, ray);\n    }\n}\n");
    let [common, rays, _] = parts();
    split_query(s + common + rays)
}

/// `rr_trace` over a list of `count` receivers, each named by `item`.
fn listed(source: &str, count: &str, item: &str, opaque: bool) -> String {
    let mut s = source.to_owned();
    swap(&mut s, ENTRY, &format!(
        "{LISTED}    if (rw_item.x >= {count}) {{ return; }}
    let gid = rw_receiver({item});
"
    ));
    swap(&mut s, OPAQUE, &format!("    let lumen_opaque = {opaque};\n"));
    s
}

/// The same over the opaque receivers' stored rays, each `at` its place, up to
/// the query that gives way to what was stored.
pub(super) fn stored(source: &str, count: &str, at: &str) -> String {
    let mut s = listed(source, count, &format!("rw_list.items[{at}]"), true);
    swap(&mut s, CLEAR, "");
    swap(&mut s, SAMPLE, &format!("        ray = rw_rays[{at}].dir;\n"));
    let from = once(&s, KEPT);
    let end = block_end(&s, from);
    s.replace_range(from..end, "");
    once(&s, query(source));
    s
}

/// What the stored ray `at` hit, as the query returns it.
pub(super) fn kept(at: &str) -> String {
    format!("rt_hit_shade(rw_kept({at}), o, l, 0.0, trace_reach, false, 0.0)")
}

/// The traced line of `s` gives way to `hit`, bound as `source` binds it.
pub(super) fn take(s: &mut String, source: &str, hit: &str) {
    let bind = if query(source) == QUERY { "let" } else { "var" };
    swap(s, query(source), &format!("        {bind} hit = {hit};\n"));
}

/// The light of the listed hits, or of the listed misses.
fn light(source: &str, misses: bool) -> String {
    let (count, at, hit) = if misses {
        ("atomicLoad(&rw_list.misses)", "arrayLength(&rw_list.items) - 1u - rw_item.x", "rw_missed(trace_reach)".to_owned())
    } else {
        ("atomicLoad(&rw_list.hits)", "rw_item.x", kept("rw_item.x"))
    };
    let mut s = stored(source, count, at);
    take(&mut s, source, &hit);
    let [common, _, light] = parts();
    split_query(s + common + light)
}

/// The one kernel over the receivers that `rays` left.
fn rest(source: &str) -> String {
    split_query(listed(source, "atomicLoad(&rw_list.rest)", "rw_rest[rw_item.x]", false) + parts()[0])
}

/// (tests) The four kernels cut from `source`.
#[cfg(test)]
pub(super) fn kernel_texts(source: &str) -> [(&'static str, String); 4] {
    [("rays", rays(source)), ("hits", light(source, false)), ("misses", light(source, true)), ("rest", rest(source))]
}

pub(super) struct Waves {
    experiment: Experiment,
    /// Of the ray kernel and of the others, which may not bind the arguments
    /// of their own dispatch.
    layouts: [wgpu::BindGroupLayout; 2],
    rays: wgpu::ComputePipeline,
    /// Over the hits, the misses and the rest.
    listed: [wgpu::ComputePipeline; 3],
    /// (`--reflect-hit-cache`) in place of the kernel over the hits.
    cache: Option<Cache>,
    /// (`--one-light-cache` bit 4) the gather's cells, where `source` reads them.
    read_cells: Option<std::sync::Arc<crate::rt_gi::lumen::hit_cache::Cells>>,
}

pub(super) struct Targets {
    list: wgpu::Buffer,
    #[cfg(test)]
    rays: wgpu::Buffer,
    groups: wgpu::Buffer,
    reset: wgpu::Buffer,
    /// Per parity of the outputs, of both layouts.
    bind: [[wgpu::BindGroup; 2]; 2],
    counts: Counts<3>,
    cache: Option<hit_cache::Targets>,
    pub bytes: u64,
}

impl Waves {
    /// None where the launch does not name the waves or the pass lacks what
    /// they are cut from: Lumen's reflections and a hit that can be stored.
    /// `outputs` are the targets of `rr_trace`.
    pub(super) fn new(d: &wgpu::Device, shared: &Shared<'_>, outputs: &[wgpu::BindGroupLayoutEntry], source: &str) -> Option<Self> {
        let experiment = Experiment::reflect_waves();
        if !(super::lumen_opaque_enabled() && crate::rt_waves::storable()) { return None; }
        let cache = Cache::new(d, shared, outputs, source);
        if !experiment.build() && cache.is_none() { return None; }
        let layouts = [&[LIST, GROUPS, RAYS, MATRICES, REST][..], &[LIST, RAYS, MATRICES, REST]]
            .map(|buffers| layout(d, outputs, buffers));
        let pipeline = |stage: usize, name: &str, source: String| shared.pipeline(d, &layouts[stage], name, "rr_trace", &source);
        let rays = pipeline(0, "rt-reflect-rays", rays(source));
        let listed = [
            pipeline(1, "rt-reflect-hits", light(source, false)),
            pipeline(1, "rt-reflect-misses", light(source, true)),
            pipeline(1, "rt-reflect-rest", rest(source)),
        ];
        let read_cells = shared.cells.filter(|_| source.contains("br_hit(")).cloned();
        Some(Self { experiment, layouts, rays, listed, cache, read_cells })
    }

    pub(super) fn active(&self) -> bool {
        self.experiment.active() || self.cache.as_ref().is_some_and(Cache::active)
    }

    /// The frame of the cells, where the hits are lit from them in this one.
    pub(super) fn cells(&self, t: &Targets) -> Option<u32> {
        self.cache.as_ref().zip(t.cache.as_ref()).and_then(|(cache, _)| cache.begun())
    }

    /// Room for one ray of every one of `receivers`, where this side runs the
    /// waves. None where the device cannot hold or dispatch them.
    pub(super) fn targets(&self, d: &wgpu::Device, receivers: (u32, u32), outputs: [[(u32, &wgpu::TextureView); 3]; 2]) -> Option<Targets> {
        use wgpu::BufferUsages as U;
        let count = u64::from(receivers.0) * u64::from(receivers.1);
        if !self.active() || count.div_ceil(64) > u64::from(d.limits().max_compute_workgroups_per_dimension) { return None; }
        let (held, matrices) = ray_bytes(&d.limits(), count)?;
        let list = buffer(d, "rt-reflect-list", 12 + 4 * count, U::STORAGE | U::COPY_DST | U::COPY_SRC);
        let groups = buffer(d, "rt-reflect-groups", 36, U::STORAGE | U::INDIRECT | U::COPY_DST);
        let reset = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rt-reflect-groups-reset"),
            contents: bytemuck::cast_slice(&[0u32, 1, 1, 0, 1, 1, 0, 1, 1]),
            usage: U::COPY_SRC,
        });
        let rays = buffer(d, "rt-reflect-rays", held, U::STORAGE | U::COPY_SRC);
        let own = [
            (LIST, &list),
            (RAYS, &rays),
            (MATRICES, &buffer(d, "rt-reflect-matrices", matrices, U::STORAGE)),
            (REST, &buffer(d, "rt-reflect-rest", 4 * count, U::STORAGE)),
            (GROUPS, &groups),
        ];
        let bind = outputs.map(|views| [0, 1].map(|stage: usize| {
            let mut entries: Vec<_> = views.iter()
                .map(|&(binding, view)| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(view) })
                .collect();
            entries.extend(own[..own.len() - stage].iter()
                .map(|&(binding, buffer)| wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() }));
            if let Some(c) = &self.read_cells {
                let (held, tags) = c.lookup();
                entries.push(wgpu::BindGroupEntry { binding: 31, resource: held.as_entire_binding() });
                entries.push(wgpu::BindGroupEntry { binding: 32, resource: tags.as_entire_binding() });
            }
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rt-reflect-waves"), layout: &self.layouts[stage], entries: &entries,
            })
        }));
        let bytes = own.iter().map(|(_, b)| b.size()).sum();
        let cache = self.cache.as_ref().filter(|c| c.active()).map(|cache| {
            let bound = outputs.map(|views| {
                let views = views.iter().map(|&(binding, view)| (binding, wgpu::BindingResource::TextureView(view)));
                let rays = own[..3].iter().map(|&(binding, buffer)| (binding, buffer.as_entire_binding()));
                views.chain(rays).map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource }).collect()
            });
            cache.targets(d, count, &bound)
        });
        Some(Targets {
            list,
            #[cfg(test)]
            rays,
            groups,
            reset,
            bind,
            counts: Counts::new(d),
            cache,
            bytes,
        })
    }

    /// The kernels, with groups 0, 1 and 3 already set, over `groups` tiles.
    /// `cells`: the hits' light comes from them.
    pub(super) fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, t: &Targets, parity: usize, groups: (u32, u32), cells: bool) {
        let [rays, listed] = &t.bind[parity];
        pass.set_pipeline(&self.rays);
        pass.set_bind_group(2, rays, &[]);
        pass.dispatch_workgroups(groups.0, groups.1, 1);
        // (measuring) the rays without their light
        if leaves_out(part::REFLECT_LIGHT) { return; }
        let cache = self.cache.as_ref().zip(t.cache.as_ref()).filter(|_| cells);
        if let Some((cache, targets)) = cache { cache.dispatch(pass, targets, parity, &t.groups); }
        pass.set_bind_group(2, listed, &[]);
        for (kernel, offset) in self.listed.iter().zip([0, 12, 24]).skip(usize::from(cache.is_some())) {
            pass.set_pipeline(kernel);
            pass.dispatch_workgroups_indirect(&t.groups, offset);
        }
    }
}

impl Targets {
    /// Encode before the pass of `Waves::dispatch`.
    pub(super) fn reset(&self, enc: &mut wgpu::CommandEncoder) {
        enc.copy_buffer_to_buffer(&self.reset, 0, &self.groups, 0, 36);
        enc.clear_buffer(&self.list, 0, Some(12));
        if let Some(cache) = &self.cache { cache.reset(enc); }
    }

    /// How many rays of a recent frame hit and missed, and how many receivers
    /// the one kernel kept. Encode after the pass of `Waves::dispatch`.
    pub(super) fn observe(&self, enc: &mut wgpu::CommandEncoder) -> Option<[u32; 3]> {
        self.counts.read(enc, &self.list, |[hits, misses, rest]| {
            eprintln!("rt-reflect waves: {hits} hits, {misses} misses, {rest} receivers in the one kernel");
        })
    }
}

impl Waves {
    /// The hits of a recent frame that were lit in full, where the others took
    /// a cell's light. Encode as `Targets::observe`.
    pub(super) fn observe_lit(&self, enc: &mut wgpu::CommandEncoder, t: &Targets) -> Option<u32> {
        self.cache.as_ref().zip(t.cache.as_ref()).and_then(|(cache, targets)| cache.observe(enc, targets))
    }
}

#[cfg(test)]
impl Targets {
    pub(super) fn list(&self) -> &wgpu::Buffer { &self.list }
    pub(super) fn cache(&self) -> Option<&hit_cache::Targets> { self.cache.as_ref() }
}

#[cfg(test)]
#[path = "waves_tests.rs"]
pub(super) mod tests;
