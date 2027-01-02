//! `--lamp-pick-fresh`, `--lamp-shadow-history`, `--lamp-tube-shadows` (all off): the split
//! lamp shadows without the mottled penumbra (restir_di/penumbra.wgsl).
//!
//! * pick fresh: each pixel's second lamp comes from one blue noise number stepped each frame,
//!   and no pick is reused from the last frame or the neighbours (the temporal pass is not
//!   encoded; the spatial one only shades);
//! * history (needs pick fresh): the share shadowed / unshadowed is kept over up to 16 frames,
//!   only the current one where a ray stops at a moving person or vehicle, and resolved over
//!   the surface in the bilateral pass's place;
//! * tube shadows: the ray's end steps along a tube lamp's length.
//!
//! The pass without them is built from restir_di.wgsl alone, as before. A lab builds these
//! too and takes the toggles `lamp_pick_fresh`, `lamp_shadow_history`, `lamp_tube_shadows`.

use super::{RestirDi, Targets};
use crate::rt_scene::RtScene;

pub const PICK_SWITCHES: [&str; 2] = ["--lamp-pick-fresh", "--no-lamp-pick-fresh"];
pub const HISTORY_SWITCHES: [&str; 2] = ["--lamp-shadow-history", "--no-lamp-shadow-history"];
pub const TUBE_SWITCHES: [&str; 2] = ["--lamp-tube-shadows", "--no-lamp-tube-shadows"];
/// (`--lamp-top-shadows`, off; lab toggle `lamp_top_shadows`; needs the fresh pick) The three
/// strongest lamps each traced, the pick among the rest, and up to 64 frames where the pixel is
/// still. Per half-size pixel: 4 shadow rays for 2, and two more lamp records read.
pub const TOP_SWITCHES: [&str; 2] = ["--lamp-top-shadows", "--no-lamp-top-shadows"];
/// The blue noise tile's side, and its seed.
const TILE: usize = 32;
const SEED: u32 = 0x1a3b_9d17;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Mode {
    pub fresh: bool,
    pub history: bool,
    pub tube: bool,
    pub top: bool,
}

impl Mode {
    pub(super) fn any(self) -> bool {
        self.fresh || self.tube
    }

    /// The history works on the fresh pick's two lamps alone.
    fn of(fresh: bool, history: bool, tube: bool) -> Self {
        Self { fresh, history: fresh && history, tube, top: false }
    }
}

fn requested(pair: [&str; 2], args: &[String]) -> bool {
    args.iter().rev().find(|a| pair.contains(&a.as_str())).is_some_and(|a| a == pair[0])
}

fn launched(args: &[String]) -> [bool; 3] {
    [requested(PICK_SWITCHES, args), requested(HISTORY_SWITCHES, args), requested(TUBE_SWITCHES, args)]
}

/// Whether the two reservoir histories are never read: the fresh pick was launched, so no
/// temporal pass runs. A lab keeps them (its toggle can put that pass back), and so does the
/// diagnostic recorder, which copies them.
pub(super) fn no_reservoir_history(fresh_launched: bool, lab: bool, recording: bool) -> bool {
    fresh_launched && !lab && !recording
}

/// Whether these pipelines are made at all.
pub(super) fn fresh_launched() -> bool {
    launched(crate::rt_gi::process_args())[0]
}

pub(super) fn built() -> bool {
    crate::lab::enabled() || launched(crate::rt_gi::process_args()).contains(&true)
}

/// This frame's mode: the launch's, or the lab's toggles.
pub(super) fn wanted() -> Mode {
    let [fresh, history, tube] = launched(crate::rt_gi::process_args());
    let mode = Mode::of(
        crate::lab::toggle_bool("lamp_pick_fresh", fresh),
        crate::lab::toggle_bool("lamp_shadow_history", history),
        crate::lab::toggle_bool("lamp_tube_shadows", tube),
    );
    let top = crate::lab::toggle_bool("lamp_top_shadows", requested(TOP_SWITCHES, crate::rt_gi::process_args()));
    Mode { top: mode.fresh && top, ..mode }
}

fn once(source: &str, old: &str, new: &str) -> String {
    assert_eq!(source.matches(old).count(), 1, "restir_di.wgsl: {old}");
    source.replacen(old, new, 1)
}

/// The split specialization with the changes of one mode, and this file's passes.
pub(super) fn source(mode: Mode) -> String {
    let mut src = include_base();
    if mode.fresh {
        src = once(&src, "rdi_res_out[idx] = rdi_split_draw(surf, tile_count, gid.xy);",
            "rdi_begin_pixel(gid.xy);\n        rdi_res_out[idx] = rdi_fresh_draw(surf, tile_count);\n        // rdi:support textureStore(rdi_history_out, hp, rdi_frame_support);");
        if mode.history {
            src = src.replace("// rdi:support ", "");
        }
    } else {
        src = once(&src, "var rng = rdi_seed(gid.xy, rdi.params.x, 3u);", "rdi_begin_pixel(gid.xy);\n    var rng = rdi_seed(gid.xy, rdi.params.x, 3u);");
    }
    if mode.tube {
        src = once(&src, "let head = rdi_lamp_head(li);", "let head = rdi_tube_head(li);");
    }
    // (the traced scene has a ray with the same last line, ahead of this pass in the module)
    let at = src.find("fn rdi_visibility_ray(").expect("the pass's ray");
    let ray = src.split_off(at);
    let end = ray.find("
}").expect("the ray's end");
    let (body, rest) = ray.split_at(end);
    src + &once(body, "return select(1.0, 0.0, h.kind == RAY_QUERY_INTERSECTION_TRIANGLE);",
        "if (h.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
        rdi_note_mover(h.instance_custom_data);
        return 0.0;
    }
    return 1.0;") + rest
}

/// The words of `clouds::blue_noise`, four thresholds in each.
fn noise_words() -> Vec<u32> {
    crate::clouds::blue_noise(TILE, SEED).chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn include_base() -> String {
    let words: Vec<String> = noise_words().iter().map(|w| format!("{w}u")).collect();
    let extra = format!("const RDI_BLUE_NOISE = array<u32, {}>({});\n{}", words.len(), words.join(", "), crate::wgsl!("penumbra.wgsl"));
    super::specialized_source_with(true, true, true, &extra)
}

struct Pipes {
    initial: wgpu::ComputePipeline,
    /// Fresh: the two lamps shaded and no more; else the temporal pass, unchanged.
    second: wgpu::ComputePipeline,
    /// Fresh: the same for the history; else the spatial pass.
    third: wgpu::ComputePipeline,
}

struct History {
    /// All four bind groups borrow views from the same Targets allocation.
    /// A full-size resize can replace it without changing the half-size extent.
    output: wgpu::TextureView,
    /// Initial stages current support in the pending history bank, which
    /// blend replaces before resolve or any diagnostic read.
    initial: [wgpu::BindGroup; 2],
    /// Reads of the last frame's history, the blend's and the resolve's, by parity.
    carry: [wgpu::BindGroup; 2],
    shade: [wgpu::BindGroup; 2],
    blend: [wgpu::BindGroup; 2],
    resolve: [wgpu::BindGroup; 2],
    // Views of the existing banks for opt-in, post-encode motion taps.
    carried: wgpu::TextureView,
    kept: [wgpu::TextureView; 2],
}

#[derive(Debug, PartialEq, Eq)]
enum HistoryAction {
    Rebind,
    Reset,
    Carry,
}

fn history_action<T: PartialEq>(
    previous: Option<Mode>, mode: Mode, bound: Option<&T>, output: &T, has_history: bool,
) -> HistoryAction {
    if bound != Some(output) {
        HistoryAction::Rebind
    } else if mode.history && previous == Some(mode) && has_history {
        HistoryAction::Carry
    } else {
        HistoryAction::Reset
    }
}

pub(super) struct Penumbra {
    fresh: [Pipes; 2],
    tube_only: Pipes,
    initial_history: wgpu::ComputePipeline,
    bgl_initial_history: wgpu::BindGroupLayout,
    carry: wgpu::ComputePipeline,
    blend: wgpu::ComputePipeline,
    resolve: wgpu::ComputePipeline,
    bgl_carry: wgpu::BindGroupLayout,
    bgl_shade: wgpu::BindGroupLayout,
    bgl_blend: wgpu::BindGroupLayout,
    bgl_resolve: wgpu::BindGroupLayout,
    targets: Option<History>,
    /// Which estimator produced the last shadow share, if any.
    previous_mode: Option<Mode>,
}

impl Penumbra {
    pub(super) fn history_views(&self, parity: usize) -> Option<(&wgpu::TextureView, &wgpu::TextureView)> {
        let h = self.targets.as_ref().filter(|_| self.previous_mode.is_some())?;
        Some((&h.carried, &h.kept[parity]))
    }

    pub(super) fn new(
        device: &wgpu::Device, rt: &RtScene, bgl_frame: &wgpu::BindGroupLayout, bgl_initial: &wgpu::BindGroupLayout,
        bgl_temporal: &wgpu::BindGroupLayout, bgl_spatial: &wgpu::BindGroupLayout, sky: bool,
    ) -> Self {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let read = |binding| entry(binding, wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        });
        let write = |binding| entry(binding, wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: RestirDi::FORMAT,
            view_dimension: wgpu::TextureViewDimension::D2,
        });
        let layout_of = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
        };
        let picks = entry(1, wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None,
        });
        let write_picks = entry(2, wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None,
        });
        let surface = entry(5, wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: super::SURF_FORMAT,
            view_dimension: wgpu::TextureViewDimension::D2,
        });
        let bgl_initial_history = layout_of("lamp-history-initial", &[write_picks, surface, write(9)]);
        let bgl_carry = layout_of("lamp-history-carry", &[picks, read(3), read(4), read(6), read(8), write(9), read(11)]);
        let bgl_blend = layout_of("lamp-history-blend", &[read(3), read(6), read(8), write(9)]);
        let bgl_shade = layout_of("lamp-history-visible", &[picks, write(7), write(9), read(11)]);
        let bgl_resolve = layout_of("lamp-history-resolve", &[read(3), read(6), write(7), read(8), read(11)]);
        let module = |mode: Mode| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("restir_di/penumbra.wgsl"),
                source: wgpu::ShaderSource::Wgsl(super::with_edge_samples(super::sky_window(source(mode), sky)).into()),
            })
        };
        let pipe = |module: &wgpu::ShaderModule, entry_point: &str, stage: &wgpu::BindGroupLayout| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry_point),
                bind_group_layouts: &[Some(rt.bind_group_layout()), Some(bgl_frame), Some(stage)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&layout),
                module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let fresh = [false, true].map(|tube| {
            let m = module(Mode { fresh: true, history: false, tube, top: false });
            Pipes {
                initial: pipe(&m, "restir_initial", bgl_initial),
                second: pipe(&m, "restir_shade", bgl_spatial),
                third: pipe(&m, "restir_shade_ratio", &bgl_shade),
            }
        });
        let m = module(Mode { fresh: false, history: false, tube: true, top: false });
        let tube_only = Pipes {
            initial: pipe(&m, "restir_initial", bgl_initial),
            second: pipe(&m, "restir_temporal", bgl_temporal),
            third: pipe(&m, "restir_spatial", bgl_spatial),
        };
        let m = module(Mode { fresh: true, history: true, tube: false, top: false });
        Self {
            fresh,
            tube_only,
            // Tube sampling affects the subsequent visibility rays only.
            initial_history: pipe(&m, "restir_initial", &bgl_initial_history),
            bgl_initial_history,
            carry: pipe(&m, "restir_history_carry", &bgl_carry),
            blend: pipe(&m, "restir_history_blend", &bgl_blend),
            resolve: pipe(&m, "restir_history_resolve", &bgl_resolve),
            bgl_carry,
            bgl_shade,
            bgl_blend,
            bgl_resolve,
            targets: None,
            previous_mode: None,
        }
    }

    /// Makes the history's textures when a frame first needs them. True when the last frame's
    /// history is there to carry.
    pub(super) fn begin(&mut self, device: &wgpu::Device, mode: Mode, targets: &Targets, has_history: bool) -> bool {
        let previous = self.previous_mode;
        self.previous_mode = mode.history.then_some(mode);
        let bound = self.targets.as_ref().map(|h| &h.output);
        // A tube ray and a centre ray, or a top-three and a single-leader
        // estimate, can disagree even with the same ranked lamp payloads.
        match history_action(previous, mode, bound, &targets.rad_out, has_history) {
            HistoryAction::Rebind => {
                self.targets = mode.history.then(|| self.history(device, targets));
                false
            }
            HistoryAction::Reset => false,
            HistoryAction::Carry => true,
        }
    }

    fn history(&self, device: &wgpu::Device, targets: &Targets) -> History {
        let size = targets.half_size;
        let view = |label| super::make_tex(device, label, size, RestirDi::FORMAT);
        let kept = [view("lamp-history-0"), view("lamp-history-1")];
        let carried = view("lamp-history-carried");
        let group = |layout: &wgpu::BindGroupLayout, entries: &[(u32, &wgpu::TextureView)], picks: Option<u32>| {
            let mut entries: Vec<_> = entries
                .iter()
                .map(|&(binding, view)| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(view) })
                .collect();
            if let Some(binding) = picks {
                entries.push(wgpu::BindGroupEntry { binding, resource: targets._res_init.as_entire_binding() });
            }
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("lamp-history"), layout, entries: &entries })
        };
        History {
            output: targets.rad_out.clone(),
            initial: [0, 1].map(|p| group(&self.bgl_initial_history, &[(5, &targets._surf[p]), (9, &kept[p])], Some(2))),
            carry: [0, 1].map(|p: usize| group(&self.bgl_carry, &[
                (3, &targets._surf[p]), (4, &targets._surf[1 - p]), (6, &targets._rad_raw),
                (8, &kept[1 - p]), (9, &carried), (11, &kept[p]),
            ], Some(1))),
            blend: [0, 1].map(|p: usize| group(&self.bgl_blend, &[(3, &targets._surf[p]), (6, &targets._rad_raw), (8, &carried), (9, &kept[p])], None)),
            // After carry the prior bank is dead until next frame's initial
            // pass. Preserve the visible spectrum there without another target.
            shade: [0, 1].map(|p: usize| group(&self.bgl_shade, &[
                (7, &targets._rad_raw), (9, &kept[1 - p]), (11, &kept[p]),
            ], Some(1))),
            resolve: [0, 1].map(|p: usize| group(&self.bgl_resolve, &[
                (3, &targets._surf[p]), (6, &targets._rad_raw), (7, &targets.rad_out),
                (8, &kept[p]), (11, &kept[1 - p]),
            ], None)),
            carried,
            kept,
        }
    }

    /// The passes after the proposal order, in the caller's compute pass.
    pub(super) fn encode(
        &self, pass: &mut wgpu::ComputePass<'_>, mode: Mode, targets: &Targets, bilateral: &wgpu::ComputePipeline,
        p: usize, groups: (u32, u32),
    ) {
        let pipes = if mode.fresh { &self.fresh[usize::from(mode.tube)] } else { &self.tube_only };
        let mut run = |pipe: &wgpu::ComputePipeline, group: &wgpu::BindGroup| {
            pass.set_pipeline(pipe);
            pass.set_bind_group(2, group, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
        };
        if let Some(h) = self.targets.as_ref().filter(|_| mode.history) {
            run(&self.initial_history, &h.initial[p]);
            // Previous incident RGB still occupies raw until shade writes the new draw.
            run(&self.carry, &h.carry[p]);
            run(&pipes.third, &h.shade[p]);
            run(&self.blend, &h.blend[p]);
            run(&self.resolve, &h.resolve[p]);
            return;
        }
        run(&pipes.initial, &targets.bg_initial[p]);
        if !mode.fresh {
            run(&pipes.second, &targets.bg_temporal[p]);
            run(&pipes.third, &targets.bg_spatial[p]);
        } else {
            run(&pipes.second, &targets.bg_spatial[p]);
        }
        run(bilateral, &targets.bg_bilateral[p]);
    }
}

#[cfg(test)]
mod history_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures, with_shader_features};
    use wgpu::naga;

    #[test]
    fn lamp_shadow_history_follows_attachments_and_sampling_mode() {
        use HistoryAction::*;
        let base = Mode::of(true, true, false);
        let modes = [base, Mode { top: true, ..base }, Mode { tube: true, ..base },
            Mode { tube: true, top: true, ..base }];
        // The full view can switch from 64 to 65 pixels and back, all
        // with 32 half-rate pixels. Each allocation has a distinct output.
        let outputs = [1u32, 2, 3];
        for old in modes {
            for mode in modes {
                let action = history_action(Some(old), mode, Some(&outputs[0]), &outputs[0], true);
                assert_eq!(action, if old == mode { Carry } else { Reset });
            }
            for pair in outputs.windows(2) {
                assert_eq!(history_action(Some(old), old, Some(&pair[0]), &pair[1], true), Rebind);
            }
            assert_eq!(history_action(None, old, None, &1, false), Rebind);
            assert_eq!(history_action(None, old, Some(&1), &1, true), Reset);
            assert_eq!(history_action(Some(old), old, Some(&1), &1, false), Reset);
            assert_eq!(history_action(Some(old), Mode::default(), Some(&1), &1, true), Reset);
        }
    }

    #[test]
    fn the_lamp_switches_follow_the_last_form_and_history_needs_the_fresh_pick() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(launched(&args(&[])), [false; 3]);
        assert_eq!(launched(&args(&["--lamp-pick-fresh", "--lamp-shadow-history", "--lamp-tube-shadows"])), [true; 3]);
        assert_eq!(launched(&args(&["--lamp-tube-shadows", "--no-lamp-tube-shadows", "--no-lamp-pick-fresh", "--lamp-pick-fresh"])), [true, false, false]);
        assert_eq!(Mode::of(false, true, false), Mode::default());
        assert!(!Mode::of(false, true, false).any() && Mode::of(false, false, true).any());
        // the old reservoir histories go only where no toggle or recorder can want them
        assert!(no_reservoir_history(true, false, false));
        assert!(!no_reservoir_history(true, true, false) && !no_reservoir_history(true, false, true));
        assert!(!no_reservoir_history(false, false, false));
    }

    /// Every module the switches build, with the station's and the shops' interior volumes and
    /// without them.
    #[test]
    fn the_lamp_penumbra_shaders_build_in_every_mode() {
        for interior_volumes in [false, true] {
            let features = ShaderFeatures { restir_di: true, interior_volumes, ..ShaderFeatures::NONE };
            with_shader_features(features, || {
                for (fresh, tube, history) in [(true, false, false), (true, true, false), (false, true, false),
                                              (true, false, true), (true, true, true)] {
                    let src = source(Mode { fresh, history, tube, top: false });
                    let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("fresh {fresh} tube {tube}: {}", e.emit_to_string(&src)));
                    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                        .validate(&module)
                        .unwrap_or_else(|e| panic!("fresh {fresh} tube {tube}: {}", e.emit_to_string(&src)));
                    for name in ["restir_initial", "restir_shade", "restir_shade_ratio", "restir_history_carry", "restir_history_blend", "restir_history_resolve"] {
                        assert!(module.entry_points.iter().any(|e| e.name == name), "{name}");
                    }
                    assert_eq!(src.contains("let head = rdi_tube_head(li);"), tube);
                    assert_eq!(src.contains("rdi_res_out[idx] = rdi_fresh_draw(surf, tile_count);"), fresh);
                }
                // the pass without the switches has none of their text
                let plain = crate::restir_di::specialized_source(true, true, true);
                assert!(!plain.contains("rdi_fresh_draw") && !plain.contains("RDI_BLUE_NOISE") && !plain.contains("rdi_note_mover"));
            });
        }
    }

    /// One blue noise number stepped by the golden ratio gives each lamp its share of 16 frames,
    /// within two (`rdi_fresh_draw`'s walk of the running sum, mirrored).
    #[test]
    fn one_stepped_number_picks_each_lamp_in_proportion() {
        let weights = [5.0f32, 3.0, 1.0, 0.6, 0.4];
        let total: f32 = weights.iter().sum();
        for start in 0..64 {
            let mut picks = [0u32; 5];
            for frame in 0..16 {
                let at = ((start as f32 + 0.5) / 64.0 + frame as f32 * 0.618_034).fract() * total;
                let mut run = 0.0;
                let pick = weights.iter().position(|&w| {
                    run += w;
                    run > at
                });
                picks[pick.unwrap_or(4)] += 1;
            }
            for (i, &n) in picks.iter().enumerate() {
                let fair = 16.0 * weights[i] / total;
                assert!((n as f32 - fair).abs() <= 2.0, "start {start}: lamp {i} picked {n} of {fair:.1}");
            }
        }
    }

    /// `rdi_fresh_draw` and the history's blend mirrored on a 5 x 5 patch under twelve lamps, a
    /// random three in ten of them hidden: the share one frame gives, its mean over frames (the
    /// truth: unbiased) and its variance, and the largest step of the long history, with one lamp
    /// traced apart and with three.
    #[test]
    fn lamp_top_shadows_keep_the_mean_and_shrink_the_noise() {
        const Y: [f32; 12] = [5.0, 3.0, 2.0, 1.5, 1.0, 1.0, 0.7, 0.6, 0.5, 0.4, 0.3, 0.3];
        let free: f32 = Y.iter().sum();
        let share = |seen: u32, apart: usize, u: f32| {
            let lit = |k: usize| if seen >> k & 1 == 1 { Y[k] } else { 0.0 };
            let rest: f32 = Y[apart..].iter().sum();
            let (mut run, mut pick) = (0.0, Y.len() - 1);
            for (k, y) in Y.iter().enumerate().skip(apart) {
                run += y;
                if run > u * rest {
                    pick = k;
                    break;
                }
            }
            ((0..apart).map(lit).sum::<f32>() + rest * lit(pick) / Y[pick]) / free
        };
        let measure = |apart: usize, most: f32, wide: f32| {
            let (mut variance, mut lean, mut step, mut seed) = (0.0f32, 0.0f32, 0.0f32, 1u32);
            const PATTERNS: usize = 200;
            for _ in 0..PATTERNS {
                let seen = (0..12).fold(0u32, |m, k| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    m | u32::from(seed >> 24 < 179) << k
                });
                let truth = (0..12).filter(|k| seen >> k & 1 == 1).map(|k| Y[k]).sum::<f32>() / free;
                let now = |px: usize, frame: usize| share(seen, apart, (px as f32 * 0.381_966 + 0.13 + frame as f32 * 0.618_034).fract());
                let each: Vec<f32> = (0..1024).map(|f| now(12, f)).collect();
                let mean = each.iter().sum::<f32>() / 1024.0;
                lean = lean.max((mean - truth).abs());
                variance += each.iter().map(|s| (s - mean) * (s - mean)).sum::<f32>() / 1024.0 / PATTERNS as f32;
                let (mut long, mut fast, mut frames) = ([0.0f32; 25], [0.0f32; 25], 0.0f32);
                let mut largest = 0.0f32;
                for frame in 0..240 {
                    let s: Vec<f32> = (0..25).map(|px| now(px, frame)).collect();
                    let quick = 1.0 / (frames + 1.0);
                    for px in 0..25 {
                        fast[px] += (s[px] - fast[px]) * quick.max(0.25);
                    }
                    let m = fast.iter().sum::<f32>() / 25.0;
                    let spread = wide * (fast.iter().map(|v| v * v).sum::<f32>() / 25.0 - m * m).max(0.0).sqrt() + 0.01;
                    frames = (frames + 1.0).min(most);
                    let was = long[12];
                    for px in 0..25 {
                        let held = long[px].clamp(m - spread, m + spread);
                        long[px] = held + (s[px] - held) / frames;
                    }
                    if frame >= 180 {
                        largest = largest.max((long[12] - was).abs());
                    }
                }
                step += largest / PATTERNS as f32;
            }
            (variance, lean, step)
        };
        let (one, three) = (measure(1, 16.0, 0.5), measure(3, 64.0, 1.0));
        println!("one frame's variance {:.5} -> {:.5}; the history's largest step {:.2} % -> {:.2} %; off the truth {:.4}, {:.4}",
            one.0, three.0, 100.0 * one.2, 100.0 * three.2, one.1, three.1);
        assert!(one.1 < 0.01 && three.1 < 0.01, "unbiased: {} {}", one.1, three.1);
        assert!(three.0 < 0.5 * one.0 && three.2 < 0.5 * one.2);
    }

    #[test]
    fn the_noise_tile_packs_every_threshold_alike() {
        let words = noise_words();
        assert_eq!(words.len(), TILE * TILE / 4);
        let mut seen = [0u32; 256];
        for w in words {
            for b in w.to_le_bytes() {
                seen[usize::from(b)] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n == (TILE * TILE / 256) as u32));
    }
}
