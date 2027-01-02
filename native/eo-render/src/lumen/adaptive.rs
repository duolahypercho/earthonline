//! `--lumen-adaptive-probes` (off): the receivers the uniform probe grid refuses
//! are served by one extra probe a 16 px tile, placed on one of them, before any
//! of them traces rays of its own. It runs between the two halves of
//! `--lumen-fallback-list`: the usual pass lists the refused receivers, then
//! `place` elects a receiver a tile, `count` counts the tiles, the probe trace
//! runs over them into an atlas of its own, and `resolve` gathers the receivers
//! that one of those probes serves and lists the rest for the fallback.
//! It changes the picture a little: those receivers read 64 probe directions
//! blended over tiles in place of eight rays of their own.
use super::hit_cache::{self, Cells};
use super::speed::{self, Experiment};
use super::waves::{self, ProbeTargets, Shared, pipeline_of};
use super::wide;
use crate::rt_scene::RtScene;
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use wgpu::util::DeviceExt;

pub const SWITCHES: [&str; 2] = ["--lumen-adaptive-probes", "--no-lumen-adaptive-probes"];
pub(crate) const TOGGLE: &str = "lumen_adaptive_probes";

const LIST: u32 = 22;
const GROUPS: u32 = 23;
const MARKS: u32 = 35;
const FIRST: u32 = 36;
const COUNTS: u32 = 37;

/// Receivers to a group: of the one-kernel fallback's list, and of the waves'.
pub(crate) const GROUP: [u32; 2] = [64, 8];

const PROBE_PIXEL: &str = "    let px = lp_pixel(tile, rt.size.zw, u32(rt.cam.w));\n";
/// The receiver's donor selection in the composed integrate source (lumen/mod.rs).
const SELECT: &str = "    var stencil = lp_select(vec2u(pixel), c, n, depth);
    if (stencil.reason <= 2u && !lp_supported(stencil, pixel, c, n, depth)) { stencil.reason = 5u; }
    lp_save(stencil, hp, lp_owners(hp, pixel, c, n, depth));
";
/// probe_cull.wgsl's window of the receivers that read a uniform probe.
const WINDOW: &str = "    let from_px = select((max(tile, vec2u(1u)) - 1u) * 16u + jitter, vec2u(0u), tile < vec2u(2u));
    let last_px = min((tile + 1u) * 16u + jitter, rt.size.zw) - 1u;
";

fn part(name: &str) -> &'static str {
    let text = crate::wgsl!("adaptive.wgsl");
    let (_, from) = text.split_once(&format!("// la:{name}\n")).expect("adaptive part");
    from.split_once("// la:").map_or(from, |(part, _)| part)
}

/// The probe trace over the adaptive atlas: a tile's probe stands on its
/// elected receiver, and a tile without one stores no light and traces nothing.
pub(crate) fn probe_source(source: &str) -> String {
    let mut s = source.to_owned();
    crate::rt_waves::swap(&mut s, PROBE_PIXEL,
        "    let la_word_here = la_marks[tile.y * lp_grid(rt.size.zw).x + tile.x];
    if (la_word_here == 0u) { textureStore(rt_out_a, vec2i(gid.xy), vec4f(0.)); return; }
    let px = la_probe_pixel(tile, la_word_here);\n");
    s.push_str(part("probe"));
    s.push_str(part("pixel"));
    s
}

/// The culled trace's window for an adaptive probe: the receivers of the 2x2
/// tiles whose centres surround them (`la_select`).
pub(crate) fn probe_window(mut source: String) -> String {
    crate::rt_waves::swap(&mut source, WINDOW, "    let from_px = max(tile * 16u, vec2u(8u)) - 8u;
    let last_px = min(tile * 16u + 23u, rt.size.zw - 1u);
");
    source
}

/// The election and its count (entries `la_place`, `la_count`).
pub(crate) fn place_source(integrate: &str, group: u32) -> String {
    let mut s = integrate.to_owned();
    s.push_str(part("mark"));
    s.push_str(part("place").replace("LA_GROUP", &group.to_string()).as_str());
    s.push_str(part("count"));
    s
}

/// The gather of the listed receivers from the adaptive probes (entry
/// `la_resolve`). Its receiver is the usual one's text with another selection.
pub(crate) fn resolve_source(integrate: &str, waves: bool) -> String {
    let header = "fn lp_receiver(";
    let from = waves::once(integrate, header);
    let mut receiver = integrate[from..waves::function_end(integrate, header)].to_owned();
    crate::rt_waves::swap(&mut receiver, header, "fn la_receiver(");
    crate::rt_waves::swap(&mut receiver, SELECT, "    let stencil = la_select(pixel, c, n, depth);\n");
    let (list, defer) = speed::list_declarations();
    let mut s = integrate.to_owned();
    s.push_str(part("probe"));
    s.push_str(part("pixel"));
    s.push_str(list);
    s.push_str(if waves { waves::defer_declarations() } else { defer });
    s.push_str(part("resolve").replace("LA_GROUP", &GROUP[usize::from(waves)].to_string()).as_str());
    s.push_str(&receiver);
    crate::rt_scene::lumen_evidence::probe::trace::resolve(super::jitter::appended(s))
}

fn buffer_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// GI submission numbers for one uninterrupted run on this view.
#[derive(Clone, Copy)]
pub(crate) struct PlacementWindow {
    first: u64,
    frame: u64,
}

impl PlacementWindow {
    pub(crate) fn at(frame: u64, previous: Option<Self>) -> Self {
        let first = previous.filter(|old| old.frame.checked_add(1) == Some(frame))
            .map_or(frame, |old| old.first);
        Self { first, frame }
    }
}

/// A mapped result belongs to its atlas. Publish the stamp and both counts
/// together so a reader cannot combine two callbacks.
#[derive(Default)]
pub(super) struct Seen {
    pending: AtomicBool,
    sample: Mutex<Option<(u64, [u32; 2])>>,
    reads: AtomicU64,
}

impl Seen {
    fn publish(&self, frame: u64, bytes: &[u8]) {
        let counts = std::array::from_fn(|i| {
            u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().expect("four bytes"))
        });
        *self.sample.lock().unwrap_or_else(|e| e.into_inner()) = Some((frame, counts));
    }

    fn latest(&self, window: PlacementWindow) -> Option<(u64, [u32; 2])> {
        let sample = *self.sample.lock().unwrap_or_else(|e| e.into_inner());
        sample.filter(|(frame, _)| (window.first..=window.frame).contains(frame))
    }

    pub(super) fn report(&self, window: PlacementWindow) -> Option<serde_json::Value> {
        let (frame, [refused, children]) = self.latest(window)?;
        Some(serde_json::json!({"gi_frame":frame, "refused":refused, "children":children}))
    }
}

pub(crate) struct Adaptive {
    pub experiment: Experiment,
    device: wgpu::Device,
    /// Of the election, its count, and the gather.
    layouts: [wgpu::BindGroupLayout; 3],
    /// Per `GROUP`.
    place: [wgpu::ComputePipeline; 2],
    count: wgpu::ComputePipeline,
    resolve: [Option<wgpu::ComputePipeline>; 2],
    /// Of the election and of the gather, and the integrate source, for `wide`.
    pipeline_layouts: [wgpu::PipelineLayout; 2],
    integrate: String,
    /// The waves' form of both for more than one row of groups (wide.rs).
    wide: OnceLock<[wgpu::ComputePipeline; 2]>,
    probes: super::Pass,
}

pub(crate) struct Targets {
    /// The adaptive atlas and, without waves, its bind group.
    atlas: super::Targets,
    waves: Option<ProbeTargets>,
    marks: wgpu::Buffer,
    /// The usual pass's list in this case, and its group count.
    first: wgpu::Buffer,
    groups: wgpu::Buffer,
    reset: wgpu::Buffer,
    counts: wgpu::Buffer,
    place: wgpu::BindGroup,
    count: wgpu::BindGroup,
    readback: wgpu::Buffer,
    pub(super) seen: Arc<Seen>,
}

/// A fallback's side of the pass for one of its two forms: where the usual pass
/// writes, and the gather that follows the probes.
pub(crate) struct Form {
    /// Per parity: the usual pass into the first list, and the gather into the
    /// fallback's own list.
    pub(crate) bind: [[wgpu::BindGroup; 2]; 2],
}

impl Adaptive {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        d: &wgpu::Device,
        experiment: Experiment,
        scene: &RtScene,
        frame: &wgpu::BindGroupLayout,
        outputs: &[wgpu::BindGroupLayoutEntry],
        atlas: wgpu::BindGroupLayoutEntry,
        cache: Option<&wgpu::BindGroupLayout>,
        cells: Option<&Arc<Cells>>,
        integrate: &str,
    ) -> Self {
        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| {
            d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("Lumen adaptive probes"), entries })
        };
        let mut gather = outputs.to_vec();
        gather.extend([buffer_entry(LIST, false), buffer_entry(GROUPS, false), buffer_entry(MARKS, true),
            buffer_entry(FIRST, true)]);
        let layouts = [
            layout(&[buffer_entry(MARKS, false), buffer_entry(FIRST, true)]),
            layout(&[buffer_entry(MARKS, false), buffer_entry(COUNTS, false)]),
            layout(&gather),
        ];
        let shared = Shared { scene, frame, cache, cells };
        let place = std::array::from_fn(|i| {
            shared.pipeline(d, &layouts[0], "lumen-adaptive-place", "la_place", &place_source(integrate, GROUP[i]))
        });
        let count = shared.pipeline(d, &layouts[1], "lumen-adaptive-count", "la_count", &place_source(integrate, GROUP[0]));
        let resolve = std::array::from_fn(|i| {
            (i == 0 || crate::rt_waves::build()).then(|| {
                shared.pipeline(d, &layouts[2], "lumen-adaptive-resolve", "la_resolve",
                    &resolve_source(integrate, i == 1))
            })
        });
        let trace = probe_source(&crate::rt_gi::lumen_source(true, false));
        let probes = super::Pass::build(d, scene, frame, &[atlas, buffer_entry(MARKS, true)], cache, cells,
            &trace, &hit_cache::ADAPTIVE_PROBES, probe_window);
        let pipeline_layouts = [&layouts[0], &layouts[2]].map(|l| shared.pipeline_layout(d, l, "lumen-adaptive-wide"));
        Self { experiment, device: d.clone(), layouts, place, count, resolve, pipeline_layouts,
            integrate: integrate.to_owned(), wide: OnceLock::new(), probes }
    }

    /// Make the waves' kernels of two dimensions, once.
    fn widen(&self) {
        self.wide.get_or_init(|| {
            let width = wide::width();
            let texts = [
                ("lumen-adaptive-place", "la_place", place_source(&self.integrate, GROUP[1])),
                ("lumen-adaptive-resolve", "la_resolve", resolve_source(&self.integrate, true)),
            ];
            std::array::from_fn(|i| {
                let (name, entry, text) = &texts[i];
                pipeline_of(&self.device, &self.pipeline_layouts[i], name, entry, &wide::source(text, width))
            })
        });
    }

    /// Room for `full` pixels and `receivers` half-resolution receivers. None
    /// where the waves are asked for and cannot hold the probes.
    pub(crate) fn targets(&self, full: (u32, u32), receivers: (u32, u32)) -> Targets {
        let d = &self.device;
        let grid = (full.0.div_ceil(16), full.1.div_ceil(16));
        use wgpu::BufferUsages as U;
        let buffer = |label, size, usage| {
            d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
        };
        let storage = U::STORAGE | U::COPY_DST | U::COPY_SRC;
        let cells = u64::from(grid.0) * u64::from(grid.1);
        let marks = buffer("Lumen adaptive marks", 4 * cells, storage);
        let first = buffer("Lumen adaptive refused", 4 + 4 * u64::from(receivers.0) * u64::from(receivers.1), storage);
        let groups = buffer("Lumen adaptive groups", 12, U::STORAGE | U::INDIRECT | U::COPY_DST | U::COPY_SRC);
        let counts = buffer("Lumen adaptive counts", 4, storage);
        let readback = buffer("Lumen adaptive readback", 8, U::COPY_DST | U::MAP_READ);
        let reset = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Lumen adaptive groups reset"),
            contents: bytemuck::cast_slice(&[0u32, 1, 1]),
            usage: U::COPY_SRC,
        });
        let atlas = self.probes.targets_with(d, full, &[(MARKS, &marks)]);
        let waves = self.probes.waves.as_ref().filter(|_| crate::rt_waves::build())
            .and_then(|w| w.targets_with(d, &atlas.atlas, grid, &[(MARKS, &marks)]));
        let bind = |layout, entries: &[(u32, &wgpu::Buffer)]| {
            let entries: Vec<_> = entries.iter()
                .map(|&(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() })
                .collect();
            d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("Lumen adaptive probes"), layout, entries: &entries })
        };
        let place = bind(&self.layouts[0], &[(MARKS, &marks), (FIRST, &first)]);
        let count = bind(&self.layouts[1], &[(MARKS, &marks), (COUNTS, &counts)]);
        Targets { atlas, waves, marks, first, groups, reset, counts, place, count, readback, seen: Default::default() }
    }

    /// The fallback's bind groups: `outputs` are the usual pass's per parity,
    /// `defer` its layout, `list` and `list_groups` the fallback's own.
    pub(crate) fn form(
        &self,
        t: &Targets,
        defer: &wgpu::BindGroupLayout,
        outputs: &[Vec<(u32, wgpu::TextureView)>; 2],
        list: &wgpu::Buffer,
        list_groups: &wgpu::Buffer,
    ) -> Form {
        let d = &self.device;
        let bind = [0, 1].map(|parity| {
            [false, true].map(|gather| {
                let mut entries: Vec<wgpu::BindGroupEntry<'_>> = outputs[parity].iter()
                    .map(|(binding, view)| wgpu::BindGroupEntry {
                        binding: *binding,
                        // The gather reads the adaptive probes where the usual pass reads the uniform ones.
                        resource: wgpu::BindingResource::TextureView(if gather && *binding == 0 {
                            &t.atlas.atlas
                        } else {
                            view
                        }),
                    })
                    .collect();
                let own: &[(u32, &wgpu::Buffer)] = if gather {
                    &[(LIST, list), (GROUPS, list_groups), (MARKS, &t.marks), (FIRST, &t.first)]
                } else {
                    &[(LIST, &t.first), (GROUPS, &t.groups)]
                };
                entries.extend(own.iter().map(|&(binding, b)| wgpu::BindGroupEntry {
                    binding, resource: b.as_entire_binding(),
                }));
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Lumen adaptive probes"),
                    layout: if gather { &self.layouts[2] } else { defer },
                    entries: &entries,
                })
            })
        });
        Form { bind }
    }

    /// Encode before the pass of `dispatch`.
    pub(crate) fn reset(&self, enc: &mut wgpu::CommandEncoder, t: &Targets) {
        enc.copy_buffer_to_buffer(&t.reset, 0, &t.groups, 0, 12);
        enc.clear_buffer(&t.first, 0, Some(4));
        enc.clear_buffer(&t.marks, 0, None);
        enc.clear_buffer(&t.counts, 0, None);
        if let Some((w, targets)) = self.probe_waves(t) { w.reset(enc, targets); }
    }

    fn probe_waves<'a>(&'a self, t: &'a Targets) -> Option<(&'a waves::ProbeWaves, &'a ProbeTargets)> {
        self.probes.waves.as_ref().filter(|_| crate::rt_waves::active()).zip(t.waves.as_ref())
    }

    /// After the usual pass filled the first list: elect, count, trace and
    /// gather. `waves` says which fallback follows. Groups 0, 1 and 3 are set.
    /// `wide`: the waves' fallback counts its groups in two dimensions.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, t: &Targets, form: &Form, parity: usize,
        waves: bool, wide: bool, grid: (u32, u32)) {
        let variant = usize::from(waves);
        if wide { self.widen(); }
        let two = self.wide.get().filter(|_| wide);
        pass.set_pipeline(two.map_or(&self.place[variant], |w| &w[0]));
        pass.set_bind_group(2, &t.place, &[]);
        pass.dispatch_workgroups_indirect(&t.groups, 0);
        pass.set_pipeline(&self.count);
        pass.set_bind_group(2, &t.count, &[]);
        pass.dispatch_workgroups((grid.0 * grid.1).div_ceil(64), 1, 1);
        let cull = speed::Experiment::probe_cull().active();
        if let Some((w, targets)) = self.probe_waves(t) {
            w.dispatch(pass, targets, cull, grid);
        } else {
            let culled = self.probes.culled.as_ref().filter(|_| cull);
            pass.set_pipeline(culled.unwrap_or(&self.probes.trace));
            pass.set_bind_group(2, &t.atlas.trace, &[]);
            pass.dispatch_workgroups(grid.0, grid.1, 1);
        }
        pass.set_pipeline(two.map_or_else(|| self.resolve[variant].as_ref().expect("the waves' gather"), |w| &w[1]));
        pass.set_bind_group(2, &form.bind[parity][1], &[]);
        pass.dispatch_workgroups_indirect(&t.groups, 0);
    }

    /// Read a recent frame's two counts back without waiting: the receivers the
    /// uniform grid refused, and the adaptive probes placed.
    pub(crate) fn observe(&self, enc: &mut wgpu::CommandEncoder, t: &Targets, window: PlacementWindow) -> Option<[u32; 2]> {
        let seen = &t.seen;
        if !seen.pending.swap(true, Ordering::AcqRel) {
            enc.copy_buffer_to_buffer(&t.first, 0, &t.readback, 0, 4);
            enc.copy_buffer_to_buffer(&t.counts, 0, &t.readback, 4, 4);
            let (buffer, seen) = (t.readback.clone(), seen.clone());
            enc.map_buffer_on_submit(&t.readback, wgpu::MapMode::Read, .., move |result| {
                if result.is_ok() {
                    if let Ok(bytes) = buffer.slice(..).get_mapped_range() {
                        seen.publish(window.frame, &bytes);
                    }
                    buffer.unmap();
                }
                seen.pending.store(false, Ordering::Release);
            });
        }
        let (_, counts) = seen.latest(window)?;
        if seen.reads.fetch_add(1, Ordering::Relaxed) % 128 == 1 {
            let [a, b] = counts;
            eprintln!("lumen adaptive probes: {b} probes for {a} receivers the uniform grid refused");
        }
        Some(counts)
    }

    #[cfg(test)]
    pub(crate) fn atlas<'a>(&self, t: &'a Targets) -> &'a wgpu::TextureView { &t.atlas.atlas }

    #[cfg(test)]
    pub(crate) fn marks<'a>(&self, t: &'a Targets) -> &'a wgpu::Buffer { &t.marks }
}

#[cfg(test)]
thread_local! { static TEST_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

#[cfg(test)]
pub(crate) fn test_on() -> bool { TEST_ON.with(std::cell::Cell::get) }

/// Build and run the adaptive probes inside `body`.
#[cfg(test)]
pub(crate) fn with_adaptive<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) { TEST_ON.with(|s| s.set(self.0)); }
    }
    let _restore = Restore(TEST_ON.with(|s| s.replace(on)));
    body()
}

/// `la_word` of adaptive.wgsl for receiver `hp` of its tile, at a frame's jitter.
#[cfg(test)]
pub(crate) fn word(hp: (u32, u32), jitter: (u32, u32)) -> u32 {
    let (tile, local) = ((hp.0 / 8, hp.1 / 8), (hp.0 % 8, hp.1 % 8));
    let far = ((2 * hp.0).abs_diff(tile.0 * 16 + jitter.0) + (2 * hp.1).abs_diff(tile.1 * 16 + jitter.1)).min(255);
    ((255 - far) << 6) | (63 - (local.1 * 8 + local.0))
}

/// `la_probe_pixel` of adaptive.wgsl.
#[cfg(test)]
pub(crate) fn pixel(tile: (u32, u32), word: u32, size: (u32, u32)) -> (u32, u32) {
    let local = 63 - (word & 63);
    ((tile.0 * 16 + 2 * (local % 8)).min(size.0 - 1), (tile.1 * 16 + 2 * (local / 8)).min(size.1 - 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lumen_adaptive_placements_stay_on_their_target_and_gi_frame() {
        let old = Seen::default();
        let first = PlacementWindow::at(8, None);
        let next = PlacementWindow::at(9, Some(first));
        let cut = PlacementWindow::at(10, None);
        assert!(old.report(first).is_none());

        // A callback may arrive a frame late. Its own frame identifies the counts.
        old.publish(8, &[0, 1, 0, 0, 7, 0, 0, 0]);
        assert_eq!(old.report(next), Some(serde_json::json!({
            "gi_frame": 8, "refused": 256, "children": 7
        })));
        assert!(old.report(PlacementWindow::at(9, None)).is_none());
        assert!(old.report(PlacementWindow::at(10, Some(first))).is_none());

        // The last callback from the old view must not label a post-cut submission.
        old.publish(9, &[25, 0, 0, 0, 3, 0, 0, 0]);
        assert!(old.report(cut).is_none());
        assert!(old.report(first).is_none());
        old.publish(10, &[0; 8]);
        assert_eq!(old.latest(cut), Some((10, [0, 0])));
        assert!(Seen::default().report(cut).is_none(), "a resized atlas starts empty");
    }

    #[test]
    fn lumen_adaptive_probes_are_off_until_named() {
        let named = |args: &[&str]| args.iter().rev()
            .find_map(|a| SWITCHES.contains(a).then(|| *a == SWITCHES[0])).unwrap_or(false);
        assert!(!named(&["--lumen", "--lumen-fallback-list"]));
        assert!(named(&[SWITCHES[1], SWITCHES[0]]));
        assert!(!named(&[SWITCHES[0], SWITCHES[1]]));
        assert!(!Experiment::adaptive_probes().build() || crate::lab::enabled());
        with_adaptive(true, || assert!(Experiment::adaptive_probes().build()));
    }

    #[test]
    fn lumen_adaptive_probes_elect_one_receiver_a_tile_in_any_order() {
        for frame in 0..8u32 {
            let jitter = (frame * 2, frame.reverse_bits() >> 28);
            let tile = (3, 5);
            let all: Vec<(u32, u32)> = (0..64).map(|i| (tile.0 * 8 + i % 8, tile.1 * 8 + i / 8)).collect();
            for &hp in &all {
                let w = word(hp, jitter);
                assert_ne!(w, 0, "0 means a tile without a receiver");
                assert_eq!(pixel(tile, w, (1920, 1080)), (2 * hp.0, 2 * hp.1));
            }
            let far = |hp: (u32, u32)| (2 * hp.0).abs_diff(tile.0 * 16 + jitter.0) + (2 * hp.1).abs_diff(tile.1 * 16 + jitter.1);
            for step in [1, 3, 7, 13] {
                let some: Vec<_> = all.iter().copied().skip(step).step_by(step).collect();
                let elected = |list: &mut dyn Iterator<Item = (u32, u32)>| list.map(|hp| word(hp, jitter)).max().unwrap();
                let won = elected(&mut some.iter().copied());
                assert_eq!(won, elected(&mut some.iter().rev().copied()));
                let at = pixel(tile, won, (1920, 1080));
                assert_eq!(far((at.0 / 2, at.1 / 2)), some.iter().map(|&hp| far(hp)).min().unwrap(), "frame {frame}");
            }
        }
        // The last column and row of an odd picture stay inside it.
        assert_eq!(pixel((1, 1), word((15, 15), (0, 0)), (31, 31)), (30, 30));
    }

    /// Every kernel of the pass is a valid module in the launches that play and
    /// the benchmarks assemble, and the switch leaves the usual texts alone.
    #[test]
    fn lumen_adaptive_probe_sources_validate() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use crate::radiance_cache::with_lumen_radiance_cache;
        use crate::rt_gi;
        use wgpu::naga;
        let validate = |source: &str, entry: &str| {
            let module = naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|e| panic!("{entry}: {}", e.emit_to_string(source)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module).unwrap_or_else(|e| panic!("{entry}: {e:?}"));
            assert!(module.entry_points.iter().any(|e| e.name == entry), "{entry}");
        };
        let base = ShaderFeatures { rt_gi: true, ..ShaderFeatures::NONE };
        let play = ShaderFeatures {
            radiance_cache: true, light_field: true, rt_refine: true, surface_lighting: true,
            dynamic_lighting: true, enclosed_light: true, interior_pbr: true, interior_volumes: true,
            underwater_gi_atten: true, hybrid_reflect: true, supermarket: true, source_lighting: true,
            rt_interior_emitters: true, ..base
        };
        for features in [base, play] {
            for on in [false, true] {
                with_shader_features(features, || rt_gi::with_lumen_screen_probes(true, || {
                    rt_gi::with_lumen_probe_visibility(true, || rt_gi::with_rt_screen_trace(on, || {
                        rt_gi::with_lumen_screen_trace(on, || rt_gi::with_lumen_surface_cache(on, || {
                            rt_gi::with_lumen_radiosity(on, || with_lumen_radiance_cache(on, || {
                                crate::rt_gi::lumen::isolated::with_test_samples(true, || {
                                    let usual = [rt_gi::lumen_source(true, false), rt_gi::lumen_source(false, false)];
                                    let [trace, integrate] = with_adaptive(true, || {
                                        [rt_gi::lumen_source(true, false), rt_gi::lumen_source(false, false)]
                                    });
                                    assert_eq!(usual, [trace.clone(), integrate.clone()]);
                                    for group in GROUP {
                                        validate(&place_source(&integrate, group), "la_place");
                                        validate(&place_source(&integrate, group), "la_count");
                                    }
                                    for waves_form in [false, true] {
                                        validate(&resolve_source(&integrate, waves_form), "la_resolve");
                                    }
                                    let probes = probe_source(&trace);
                                    validate(&probes, "rt_trace");
                                    validate(&probe_window(speed::culled_trace(probes.clone())), "rt_trace");
                                    validate(&waves::probe_rays(&probes, false), "rt_trace");
                                    validate(&probe_window(waves::probe_rays(&probes, true)), "rt_trace");
                                    validate(&waves::probe_shade(&probes), "rt_wave_shade");
                                    if features.light_field && features.radiance_cache && on {
                                        for (_, _, entry, source) in hit_cache::ADAPTIVE_PROBES.kernels(&probes, false) {
                                            validate(&source, entry);
                                        }
                                    }
                                })
                            }))
                        }))
                    }))
                }));
            }
        }
    }
}
