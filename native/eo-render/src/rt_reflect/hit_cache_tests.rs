//! `--reflect-hit-cache` against the one kernel: the same bits when every hit
//! is lit in full, and the same light on average from the cells.
use super::*;
use crate::look;
use crate::rt_gi::lumen::hit_cache::{Cells, TestMode, with_test_mode};
use crate::rt_gi::lumen::speed::gpu::waves as gather;
use crate::rt_reflect::waves::tests::{How, View, launch, play};
use crate::rt_reflect::{RtReflect, mirror, source_with_hemisphere};
use crate::rt_scene::exact_tests::visibility::{Scene, scene_of};
use crate::rt_waves::with_test_waves;
use eo_water::field::half_to_f32;
use std::sync::Arc;

/// Every kernel's text in the launch permutations, without a device.
#[test]
fn reflect_hit_cache_sources_validate() {
    use wgpu::naga;
    let modes = [play(), look::ShaderFeatures { enclosed_light: true, ..play() },
        look::ShaderFeatures { cinematic_reflections: true, ..play() }];
    for f in modes {
        for on_screen in [false, true] {
            // (`--car-sharp-reflections`) the skip of a ray's own copy is in the text both read
            launch(f, on_screen, || for late in [false, true] {
                // (`--mirror-shell-late`) the line the waves cut at is then another
                crate::ray_guards::with_shell_late(late, || for (hemisphere, sharp) in [(false, false), (true, false), (false, true), (true, true)] {
                    for (name, _, entry, text) in kernels(&mirror::with_enabled(sharp, || source_with_hemisphere(hemisphere))) {
                        let module = naga::front::wgsl::parse_str(&text).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&text)));
                        assert!(module.entry_points.iter().any(|e| e.name == entry), "{name}: {entry}");
                        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                            .validate(&module).unwrap_or_else(|e| panic!("{name}: {e:?}"));
                    }
                });
            });
        }
    }
}

/// The pass with cells of its own, over the traced scene.
struct Play {
    ctx: crate::GpuContext,
    pass: RtReflect,
    cells: Arc<Cells>,
    bg: wgpu::BindGroup,
    vp: glam::Mat4,
}

fn play_with(mode: TestMode, sea: bool, metal: f32, body: impl FnOnce(&Play)) {
    let Some(ctx) = crate::rt_scene::test_context() else {
        eprintln!("SKIP: no ray-query adapter");
        return;
    };
    let vp = crate::camera::Camera::new(gather::EYE, 0., 0., 1.6).view_proj_rel();
    launch(play(), true, || with_test_waves(|| with_test_mode(mode, || {
        let Scene { ctx, scene, bg } = scene_of(ctx, &[[0.; 16]], &gather::look_uniform(vp), true, sea, metal);
        let cache = crate::radiance_cache::RadianceCache::new(&ctx.device, &scene);
        let cells = Cells::new(&ctx.device).expect("the cells");
        let pass = RtReflect::new_with_cache(&ctx.device, &ctx.queue, &scene, Some(&cache), Some(&cells));
        body(&Play { ctx, pass, cells, bg, vp });
    })));
}

impl Play {
    fn view(&self, seed: u32) -> View<'_> { View::new(&self.ctx, &self.pass, &self.bg, self.vp, seed) }

    /// Hits, and those of them lit in full, of the last run.
    fn counts(&self, view: &View<'_>) -> [u32; 2] {
        let held = view.targets.waves.as_ref().unwrap();
        let first = |b: &wgpu::Buffer| u32::from_le_bytes(gather::read_buffer(&self.ctx, b)[..4].try_into().unwrap());
        [first(held.list()), first(held.cache().expect("their buffers").list())]
    }
}

#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn reflect_hit_cache_in_full_matches_the_one_kernel_gpu() {
    play_with(TestMode::AllInFull, true, 0., |p| {
        for seed in [1, 1001] {
            let view = p.view(seed);
            for frame in [2, 5, 8] {
                let was = view.trace(frame, How::One);
                assert!(was != view.trace(frame + 6, How::One), "the frames' rays differ");
                let now = view.trace(frame, How::Cells(&p.cells));
                for (what, (a, b)) in ["radiance", "geometry", "direction"].into_iter().zip(was.iter().zip(&now)) {
                    assert!(a == b, "seed {seed} frame {frame}: {what} differs");
                }
                let [hits, lit] = p.counts(&view);
                eprintln!("reflection cache in full: {lit} of {hits} hits lit");
                assert!(hits > 0 && lit == hits);
            }
        }
    });
}

/// The light of the rough receivers is the one kernel's on average, from few
/// full evaluations; a smooth one's is its own ray's; and the same frames give
/// the same bits.
fn cells_hold_the_mean(metal: f32, close: f64) {
    const FRAMES: u32 = 96;
    const FROM: u32 = 33;
    // Without the sea, which has no cells and would take most of these rays.
    play_with(TestMode::Cells, false, metal, |p| {
        for seed in [1, 1001] {
            let view = p.view(seed);
            let rough = view.roughness();
            // A frame count of its own, so that a second run starts with empty cells.
            let run = |cells: bool| {
                let (mut sum, mut last, mut first) = (vec![0f64; rough.len()], vec![], [0; 2]);
                for frame in 1..=FRAMES {
                    let now = view.trace(frame, if cells { How::Cells(&p.cells) } else { How::One });
                    if cells && frame == 1 { first = p.counts(&view); }
                    for (s, texel) in sum.iter_mut().zip(now[0].chunks(8)).filter(|_| frame >= FROM) {
                        for c in texel[..6].chunks(2) { *s += f64::from(half_to_f32(u16::from_le_bytes([c[0], c[1]]))); }
                    }
                    last = now[0].clone();
                }
                (sum, last, first)
            };
            let (old, old_last, _) = run(false);
            let (new, new_last, first) = run(true);
            let [hits, lit] = p.counts(&view);
            let (_, again, _) = run(true);
            assert!(new_last == again, "seed {seed}: the same frames twice");
            for (name, part) in [("rough", true), ("smooth", false)] {
                let of = |v: &[f64]| v.iter().zip(&rough).filter(|(_, r)| (**r >= 0.25) == part).map(|(v, _)| *v).collect::<Vec<_>>();
                let (a, b) = (of(&old), of(&new));
                let (total_a, total_b) = (a.iter().sum::<f64>(), b.iter().sum::<f64>());
                let off = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).sum::<f64>() / total_a;
                eprintln!("reflection cache seed {seed} {name}: {:.4} of the one kernel's light, texels off by {off:.4} of it", total_b / total_a);
                assert!((total_b / total_a - 1.).abs() < close, "seed {seed} {name}: {total_a} {total_b}");
            }
            let same = old_last.chunks(8).zip(new_last.chunks(8)).zip(&rough).filter(|(_, r)| **r < 0.25)
                .fold([0, 0], |[same, all], ((a, b), _)| [same + usize::from(a == b), all + 1]);
            eprintln!("reflection cache seed {seed}: of {hits} hits lit in full {} in frame 1, {lit} in frame {FRAMES}; \
                smooth receivers with the one kernel's bits: {} of {}", first[1], same[0], same[1]);
            assert!(lit < hits, "some hits take a cell's light");
        }
    });
}

#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn reflect_hit_cache_cells_hold_the_mean_gpu() { cells_hold_the_mean(0., 0.02); }

/// The same on metal, whose cells are by direction.
#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn reflect_hit_cache_cells_hold_the_mean_on_metal_gpu() { cells_hold_the_mean(1., 0.05); }
