//! `--reflect-hit-cache`: the opaque receivers' reflection hits lit from the
//! cells of `--lumen-hit-cache` (hit_cache.wgsl). In place of the waves' kernel
//! that lights every hit (waves.rs) it runs five: find each hit's cell, pick
//! the hits to be lit in full, light those, put what they found into the cells,
//! and give every other ray its cell's light. The misses, water, lakes and
//! glass are the waves'. The picture changes a little, because a ray from a
//! rough surface takes its cell's mean for the light at its own hit.
use super::waves::{self, LIST, MATRICES, RAYS};
use crate::rt_gi::lumen::hit_cache::{self as cells, Kernel, Kernels, PLACE, SHADE};
use crate::rt_gi::lumen::speed::Experiment;
use crate::rt_gi::lumen::waves::{Shared, function_end, once};
use crate::rt_waves::{split_query, swap};

pub(super) use cells::Targets;

/// The hit's light, and what the world cache sends to it.
const LIT: &str = "            rad = rr_bounced_hit(hit, o, l, true);\n";
const BOUNCE: &str = "    let bounce = rc_sample_irradiance(o + h.t * d, h.n, -d);\n";

/// A part of hit_cache.wgsl. The unnamed one is in every module.
fn part(name: &str) -> &'static str {
    let text = crate::wgsl!("hit_cache.wgsl");
    let from = if name.is_empty() {
        text
    } else {
        text.split_once(&format!("// reflect:{name}\n")).expect("reflection cache part").1
    };
    from.split_once("// reflect:").map_or(from, |(part, _)| part)
}

/// `s` with the stored rays, the cells and the named part.
fn module(mut s: String, place: bool, name: &str) -> String {
    let [stored, _, kept] = waves::parts();
    for text in [stored, kept, cells::part("")] { s.push_str(text); }
    if place { s.push_str(cells::part("place")); }
    for text in [part(""), part(name)] { s.push_str(text); }
    split_query(s)
}

/// Entries `rr_trace`, which finds a cell for every hit, and `rh_pick`.
fn find(source: &str) -> String {
    let mut s = waves::stored(source, "atomicLoad(&rw_list.hits)", "rw_item.x");
    let from = once(&s, waves::query(source));
    let end = function_end(&s, waves::LISTED);
    s.replace_range(from..end, "        rh_find(rw_item.x, o, l, rough);\n        textureStore(rr_out_b, hp, vec4f(n, vd));\n    }\n}\n");
    #[allow(unused_mut)]
    let mut s = module(s, true, "find");
    #[cfg(test)]
    if cells::test_mode() == Some(cells::TestMode::AllInFull) {
        swap(&mut s, "    // rh:all-in-full\n", "    if (true) { return; }\n");
    }
    s
}

/// The waves' light of a hit, over the picked ones.
fn light(source: &str) -> String {
    const AT: &str = "lh_list.items[rw_item.x]";
    let mut s = waves::stored(source, "atomicLoad(&lh_list.hits)", AT);
    waves::take(&mut s, source, &waves::kept(AT));
    swap(&mut s, LIT, &format!("            rh_at = {AT};\n{LIT}            rh_keep(hit, rad);\n"));
    swap(&mut s, BOUNCE, &BOUNCE.replace("rc_sample_irradiance", "rh_bounce"));
    module(s, false, "light")
}

/// In the order they run.
fn kernels(source: &str) -> Vec<Kernel> {
    let (find, finish) = (find(source), module(source.to_owned(), false, "finish"));
    vec![
        ("find", PLACE, "rr_trace", find.clone()),
        ("pick", PLACE, "rh_pick", find),
        ("light", SHADE, "rr_trace", light(source)),
        ("learn", SHADE, "rh_learn", finish.clone()),
        ("finish", SHADE, "rh_finish", finish),
    ]
}

pub(super) struct Cache {
    experiment: Experiment,
    kernels: Kernels,
}

impl Cache {
    /// None where the launch does not name it, has no cells, or lights a hit
    /// without the world cache.
    pub(super) fn new(d: &wgpu::Device, shared: &Shared<'_>, outputs: &[wgpu::BindGroupLayoutEntry], source: &str) -> Option<Self> {
        let experiment = Experiment::reflect_hit_cache();
        let cells = shared.cells.filter(|_| experiment.build() && source.contains(LIT) && source.contains(BOUNCE))?;
        let kernels = Kernels::new(d, shared, cells, "rt-reflect", outputs, &[LIST, RAYS, MATRICES], kernels(source));
        Some(Self { experiment, kernels })
    }

    pub(super) fn active(&self) -> bool { self.experiment.active() && self.kernels.active() }

    /// The frame of the cells that the gather has prepared in this one. Ask
    /// once a frame.
    pub(super) fn begun(&self) -> Option<u32> {
        let frame = self.kernels.cells().begun();
        frame.filter(|_| self.active())
    }

    /// `own` are the outputs and the rays' buffers per parity.
    pub(super) fn targets(&self, d: &wgpu::Device, rays: u64, own: &[Vec<wgpu::BindGroupEntry<'_>>]) -> Targets {
        self.kernels.targets(d, rays, own)
    }

    /// Every hit's light, with groups 0, 1 and 3 already set. `hits` holds the
    /// groups over all of them.
    pub(super) fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, t: &Targets, parity: usize, hits: &wgpu::Buffer) {
        self.kernels.run(pass, t, parity, [(hits, 0), (hits, 0), (t.groups(), 0), (t.groups(), 0), (hits, 0)]);
    }

    /// How many hits of a recent frame were lit in full.
    pub(super) fn observe(&self, enc: &mut wgpu::CommandEncoder, t: &Targets) -> Option<u32> {
        self.kernels.observe(enc, t).map(|[hits, _]| hits)
    }
}

#[cfg(test)]
#[path = "hit_cache_tests.rs"]
mod tests;
