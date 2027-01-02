//! `--lumen-hit-cache` against the waves it is cut from: the same picture when
//! every hit is lit in full, the same light on average from the cells, and a
//! table that gives a key one place and forgets what is no longer hit.
use super::*;
use eo_water::field::half_to_f32;
use crate::rt_scene::exact_tests::visibility::editable_light_scene;
use lumen::hit_cache::{Cells, TestMode, with_test_mode};

const SIZE: (u32, u32) = (64, 48);

/// A gather's buffers for both of its sets of rays, over one view's textures.
struct Sets<'a> {
    gi: &'a RtGi,
    probes: lumen::waves::ProbeTargets,
    listed: lumen::fallback_list::Targets,
}

/// What a frame left: the probes' atlas, the receivers, and the hits and misses
/// lit in full, of the probes' rays and of the listed receivers'.
struct Frame {
    atlas: Vec<u8>,
    out: Outputs,
    lit: [Option<[u32; 2]>; 2],
}

impl<'a> Sets<'a> {
    fn new(view: &View<'_>, gi: &'a RtGi) -> Self {
        let d = &view.ctx.device;
        let probes = Self::waves(gi).targets(d, &view.probes.atlas, Self::grid(view)).unwrap();
        let entries = view.views();
        let bound = std::array::from_fn(|p| entries[p].iter().map(|(binding, v)| wgpu::BindGroupEntry {
            binding: *binding, resource: T(v),
        }).collect::<Vec<_>>());
        let listed = gi.fallback_list.as_ref().expect("fallback list")
            .targets(d, view.half, &bound, view.views(), view.size).unwrap();
        Self { gi, probes, listed }
    }

    fn waves(gi: &RtGi) -> &lumen::waves::ProbeWaves {
        gi.probes.as_ref().unwrap().waves.as_ref().expect("probe waves")
    }

    fn grid(view: &View<'_>) -> (u32, u32) { (view.size.0.div_ceil(16), view.size.1.div_ceil(16)) }

    /// Both passes of one frame, as `RtGi` encodes them.
    fn run(&self, view: &View<'_>, cache: &wgpu::BindGroup, frame: u32) -> Frame {
        fn begin<'e>(enc: &'e mut wgpu::CommandEncoder, groups: [&wgpu::BindGroup; 3]) -> wgpu::ComputePass<'e> {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for (i, group) in [0, 1, 3].into_iter().zip(groups) { pass.set_bind_group(i, group, &[]); }
            pass
        }
        let (waves, list) = (Self::waves(self.gi), self.gi.fallback_list.as_ref().unwrap());
        let tex = view.probes.atlas.texture();
        write_texture(&view.ctx.queue, &view.probes.atlas, &vec![0x3cu8; (tex.width() * tex.height() * 8) as usize]);
        let observe = |enc: &mut wgpu::CommandEncoder| {
            [waves.observe(enc, &self.probes), list.observe_hits(enc, &self.listed)]
        };
        let out = view.integrate(|enc| {
            let groups = [view.bg, &view.frame, cache];
            if let Some(cells) = &self.gi.hit_cells { cells.begin(enc, frame); }
            waves.reset(enc, &self.probes);
            waves.dispatch(&mut begin(enc, groups), &self.probes, true, Self::grid(view));
            list.reset(enc, &self.listed);
            list.dispatch(&mut begin(enc, groups), &self.listed, 0, (view.half.0.div_ceil(8), view.half.1.div_ceil(8)));
            observe(enc);
        });
        // Reading the outputs waited for that frame, so its counts are here.
        let mut enc = view.ctx.device.create_command_encoder(&Default::default());
        let lit = observe(&mut enc);
        view.ctx.queue.submit([enc.finish()]);
        Frame { atlas: read_texture(view.ctx, &view.probes.atlas), out, lit }
    }
}

/// The table's tags, and each cell's light and state, with its bounce checked.
fn table(ctx: &crate::GpuContext, cells: &Cells) -> (Vec<u32>, Vec<([f32; 3], u32)>) {
    let [tags, cells] = cells.table().map(|b| read_buffer(ctx, b));
    let word = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
    let three = |c: &[u8]| std::array::from_fn(|i| f32::from_bits(word(&c[4 * i..4 * i + 4])));
    let cells = cells.chunks(32)
        .map(|c| {
            let (bounce, asked): ([f32; 3], u32) = (three(&c[16..]), word(&c[28..]));
            assert!(asked & 255 <= 4 && bounce.iter().all(|v| v.is_finite() && *v >= 0.), "{bounce:?} {asked}");
            (three(c), word(&c[12..16]))
        })
        .collect();
    (tags.chunks(4).map(word).collect(), cells)
}

/// What every case shares: play's launch over the traced scene, with a radiance
/// cache at group 3.
struct Play {
    ctx: crate::GpuContext,
    scene: RtScene,
    bg: wgpu::BindGroup,
    cache: crate::radiance_cache::RadianceCache,
    vp: Mat4,
}

fn play(sea: bool, metal: f32, body: impl FnOnce(&Play)) {
    play_with_light(sea, metal, |p, _, _| body(p));
}

fn play_with_light(sea: bool, metal: f32, body: impl FnOnce(&Play, &wgpu::Buffer, &wgpu::Buffer)) {
    let vp = crate::camera::Camera::new(EYE, 0., 0., 1.6).view_proj_rel();
    let Some(ctx) = crate::rt_scene::test_context() else {
        eprintln!("SKIP: no ray-query adapter");
        return;
    };
    look::with_shader_features(play_features(), || launch(|| {
        rt_gi::with_lumen_surface_cache(false, || rt_gi::with_lumen_radiosity(false, || {
            crate::radiance_cache::with_lumen_radiance_cache(true, || {
                let (Scene { ctx, scene, bg }, lights, count) =
                    editable_light_scene(ctx, &[[0.; 16]], &look_uniform(vp), true, sea, metal);
                let cache = crate::radiance_cache::RadianceCache::new(&ctx.device, &scene);
                body(&Play { ctx, scene, bg, cache, vp }, &lights, &count);
            })
        }))
    }));
}

impl Play {
    fn gather(&self, mode: Option<TestMode>) -> RtGi {
        let make = || RtGi::new_with_radiance_cache(&self.ctx.device, &self.ctx.queue, &self.scene,
            Some(self.cache.sample_bind_group_layout()));
        let gi = match mode {
            Some(mode) => with_test_mode(mode, make),
            None => make(),
        };
        assert_eq!(gi.hit_cells.is_some(), mode.is_some(), "the cells exist only where they are asked for");
        gi
    }

    fn view<'a>(&'a self, gi: &'a RtGi, inputs: &Inputs, frame: u32) -> View<'a> {
        let mut view = View::bound(&self.ctx, &self.scene, &self.bg, gi, SIZE, inputs);
        view.eye = EYE;
        view.set_frame(self.vp, frame);
        view
    }

    /// One frame of `gi` over a surface.
    fn frame(&self, gi: &RtGi, surface: Surface, frame: u32) -> Frame {
        let view = self.view(gi, &inputs(surface, SIZE, frame, self.vp), frame);
        Sets::new(&view, gi).run(&view, self.cache.sample_bind_group(), frame)
    }
}

fn halves(bytes: &[u8]) -> impl Iterator<Item = u16> + '_ { bytes.chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]])) }

/// How many halves differ, and the most steps between two of them.
fn half_steps(a: &[u8], b: &[u8]) -> (usize, u32) {
    let step = |h: u16| if h & 0x8000 != 0 { 0x8000 - i32::from(h) } else { i32::from(h) };
    assert_eq!(a.len(), b.len());
    halves(a).zip(halves(b)).fold((0, 0), |(n, most), (a, b)| {
        let steps = step(a).abs_diff(step(b));
        (n + usize::from(steps > 0), most.max(steps))
    })
}

/// How many floats differ, and the largest difference over its texel's size.
fn float_steps(a: &[u8], b: &[u8], width: usize) -> (usize, f32) {
    assert_eq!(a.len(), b.len());
    let floats = |bytes: &[u8]| bytes.chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
    floats(a).chunks(width).zip(floats(b).chunks(width)).fold((0, 0.), |(n, most), (a, b)| {
        let size = a.iter().chain(b).fold(1e-6f32, |m, v| m.max(v.abs()));
        a.iter().zip(b).filter(|(a, b)| a.to_bits() != b.to_bits())
            .fold((n, most), |(n, most), (a, b)| (n + 1, most.max((a - b).abs() / size)))
    })
}

/// With every hit lit in full, the five kernels are the waves' one shade
/// kernel. The light crosses a buffer between two of them, so the compiler may
/// round it once more: at most a step of the stored value, and seldom.
#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_hit_cache_in_full_matches_the_waves_gpu() {
    play(true, 0., |p| {
        let (was, new) = (p.gather(None), p.gather(Some(TestMode::AllInFull)));
        let (mut rays, mut lit, mut words, mut differ) = ([0; 4], [[0u32; 2]; 2], 0, [0; 5]);
        for surface in SURFACES {
            for frame in [1, 4, 7] {
                let case = format!("{surface:?} frame {frame}");
                let view = p.view(&was, &inputs(surface, SIZE, frame, p.vp), frame);
                let old_sets = Sets::new(&view, &was);
                let group = p.cache.sample_bind_group();
                let old = old_sets.run(&view, group, frame);
                for (sum, n) in rays.iter_mut().zip(kinds(&read_buffer(&p.ctx, old_sets.probes.rays_buffer()))) { *sum += n; }
                let new = Sets::new(&view, &new).run(&view, group, frame);
                for (sum, seen) in lit.iter_mut().zip(new.lit) {
                    let seen = seen.expect("counts read back");
                    for i in 0..2 { sum[i] += seen[i]; }
                }
                words += new.atlas.len() / 2;
                let halves = [half_steps(&old.atlas, &new.atlas), half_steps(&old.out.gather, &new.out.gather)];
                let floats = [
                    float_steps(&old.out.geometry, &new.out.geometry, 4),
                    float_steps(&old.out.angular, &new.out.angular, 4),
                    float_steps(&old.out.support, &new.out.support, 2),
                ];
                for (i, n) in halves.map(|h| h.0).into_iter().chain(floats.map(|f| f.0)).enumerate() { differ[i] += n; }
                assert!(halves[0].1 <= 1, "{case}: atlas {:?}", halves[0]);
                assert!(halves[1].1 <= 2, "{case}: gather {:?}", halves[1]);
                assert!(floats.iter().all(|f| f.1 < 1e-4), "{case}: geometry, angular, support {floats:?}");
            }
        }
        eprintln!("hit cache in full: probe rays screen {} miss {} static {} moving {}; lit {lit:?} (hits, misses; probes, receivers); \
            words that differ: atlas {} of {words}, gather {}, geometry {}, angular {}, support {}",
            rays[0], rays[1], rays[2], rays[3], differ[0], differ[1], differ[2], differ[3], differ[4]);
        assert!(rays.iter().all(|&n| n > 0), "every kind of stored ray");
        assert!(lit.iter().flatten().all(|&n| n > 0), "hits and misses in both sets");
        assert!(differ[0] * 100 < words, "rounding should be seldom");
    });
}

/// The cells' light is the waves' on average, from few full evaluations, and
/// the same frames give the same bits.
#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_hit_cache_cells_hold_the_mean_gpu() { cells_hold_the_mean(0., 0.02); }

/// The same on metal, whose cells are by direction. Its scattered rays make the
/// two means less sure.
#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_hit_cache_cells_hold_the_mean_on_metal_gpu() { cells_hold_the_mean(1., 0.04); }

fn cells_hold_the_mean(metal: f32, close: f64) {
    const FRAMES: u32 = 96;
    const FROM: u32 = 33;
    /// Each colour word's sum over the frames from FROM, of the atlas and of the receivers.
    struct Run { sums: [Vec<f64>; 2], lit: Vec<[[u32; 2]; 2]>, last: Frame }
    // Without the sea, which has no cells and would take most of these rays.
    play(false, metal, |p| {
        let (was, new) = (p.gather(None), p.gather(Some(TestMode::Cells)));
        let full = p.gather(Some(TestMode::AllInFull));
        for surface in [Surface::Axes, Surface::Noise, Surface::Refused] {
            let run = |gi: &RtGi| {
                let (mut sums, mut lit, mut last) = ([vec![], vec![]], vec![], None);
                for frame in 1..=FRAMES {
                    let now = p.frame(gi, surface, frame);
                    lit.push(now.lit.map(Option::unwrap_or_default));
                    if frame >= FROM {
                        for (sum, bytes) in sums.iter_mut().zip([&now.atlas, &now.out.gather]) {
                            sum.resize(bytes.len() / 2, 0f64);
                            for (i, (s, h)) in sum.iter_mut().zip(halves(bytes)).enumerate() {
                                if i % 4 < 3 { *s += f64::from(half_to_f32(h)); }
                            }
                        }
                    }
                    last = Some(now);
                }
                Run { sums, lit, last: last.unwrap() }
            };
            let (old, new_run, again) = (run(&was), run(&new), run(&new));
            assert!(new_run.last.atlas == again.last.atlas, "{surface:?}: the same frames twice, atlas");
            new_run.last.out.assert_same(&again.last.out, (SIZE.0 / 2, SIZE.1 / 2), "the same frames twice");
            for (name, a, b) in [("atlas", &old.sums[0], &new_run.sums[0]), ("gather", &old.sums[1], &new_run.sums[1])] {
                let (total_a, total_b) = (a.iter().sum::<f64>(), b.iter().sum::<f64>());
                if total_a == 0. {
                    assert_eq!(total_b, 0.);
                    continue;
                }
                let off = a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum::<f64>() / total_a;
                eprintln!("hit cache {surface:?} {name}: {:.4} of the waves' light, texels off by {off:.4} of it on average", total_b / total_a);
                assert!((total_b / total_a - 1.).abs() < close, "{surface:?} {name}: {total_a} {total_b}");
            }
            eprintln!("hit cache {surface:?}: hits and misses lit in full, probes then receivers: frame 1 {:?}, 2 {:?}, 9 {:?}, {FRAMES} {:?}",
                new_run.lit[0], new_run.lit[1], new_run.lit[8], new_run.lit.last().unwrap());
            let hits = |lit: &[[u32; 2]; 2]| lit[0][0] + lit[1][0];
            let (all, lit) = (hits(&p.frame(&full, surface, FRAMES).lit.map(Option::unwrap_or_default)), hits(new_run.lit.last().unwrap()));
            eprintln!("hit cache {surface:?}: {} of {all} hits took a cell's light", all - lit);
            assert!((all - lit) * 2 > all, "the cells should answer most");
            let (tags, cells) = table(&p.ctx, new.hit_cells.as_ref().unwrap());
            for (bucket, tags) in tags.chunks(8).enumerate() {
                for i in 0..8 {
                    assert!(tags[i] == 0 || !tags[..i].contains(&tags[i]), "bucket {bucket}: a key in two places");
                }
            }
            let used = tags.iter().filter(|&&t| t != 0).count();
            let lit = tags.iter().zip(&cells).filter(|(t, c)| **t != 0 && c.1 & 255 != 0).count();
            eprintln!("hit cache {surface:?}: {used} cells, {lit} with light");
            assert!(lit > 0);
            let by_direction = cells.iter().filter(|c| c.1 & 255 == 255).count();
            eprintln!("hit cache {surface:?}: {by_direction} of them have a cell for each direction");
            assert_eq!(by_direction > 0, metal > 0.);
            assert!(cells.iter().all(|c| c.0.iter().all(|v| v.is_finite() && *v >= 0.)));
        }
    });
}

#[path = "adaptive_tests.rs"]
mod adaptive;

#[path = "wide_tests.rs"]
mod wide_pictures;

#[path = "list_once_tests.rs"]
mod list_once;

#[path = "probe_share_tests.rs"]
mod probe_shared;

#[path = "hit_regions_tests.rs"]
mod regions;

#[path = "layout_tests.rs"]
mod layouts;

/// A cell that no ray ends in is given up.
/// Leaving the tap out for the rays that teach changes no bit: not of the gather, and not of
/// what the cells hold.
#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_hit_cache_without_the_taught_rays_tap_is_bit_equal_gpu() {
    // (metal: its view-dependent hits teach nothing that they take, and keep the tap)
    for metal in [0., 1.] {
        play(true, metal, |p| {
            let new = p.gather(Some(TestMode::Cells));
            lumen::hit_cache::TAP_ALWAYS.set(true);
            let was = p.gather(Some(TestMode::Cells));
            lumen::hit_cache::TAP_ALWAYS.set(false);
            let mut lit = 0;
            for surface in SURFACES {
                for frame in 1..=40 {
                    let (old, now) = (p.frame(&was, surface, frame), p.frame(&new, surface, frame));
                    let case = format!("metal {metal}, {surface:?} frame {frame}");
                    assert!(old.atlas == now.atlas && old.out.gather == now.out.gather, "{case}: the light");
                    assert!(old.out.geometry == now.out.geometry && old.out.angular == now.out.angular && old.out.support == now.out.support, "{case}");
                    lit += now.lit.iter().flatten().map(|n| n[0]).sum::<u32>();
                }
                let [old, now] = [&was, &new].map(|gi| table(&p.ctx, gi.hit_cells.as_ref().unwrap()));
                assert!(old.0 == now.0 && old.1 == now.1, "metal {metal}, {surface:?}: the cells");
            }
            assert!(lit > 0, "no hit was lit");
        });
    }
}

#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_hit_cache_gives_up_idle_cells_gpu() {
    play(true, 0., |p| {
        let gi = p.gather(Some(TestMode::Cells));
        let used = || table(&p.ctx, gi.hit_cells.as_ref().unwrap()).0.iter().filter(|&&t| t != 0).count();
        for frame in 1..=4 { p.frame(&gi, Surface::Noise, frame); }
        let full = used();
        // Then only sky: no probe is listed and no receiver is shaded.
        let pixels = (SIZE.0 * SIZE.1) as usize;
        let sky = Inputs { normals: vec![encode_normal(Vec3::Z, 0); pixels], depth: vec![0.; pixels] };
        let view = p.view(&gi, &sky, 5);
        let sets = Sets::new(&view, &gi);
        let mut left = vec![];
        for frame in 5..=100 {
            view.set_frame(p.vp, frame);
            sets.run(&view, p.cache.sample_bind_group(), frame);
            if frame % 16 == 4 { left.push(used()); }
        }
        eprintln!("hit cache: {full} cells after 4 frames, then unused, at frames 20, 36, ...: {left:?}");
        assert!(full > 0);
        assert_eq!(left[2], full, "cells stay while they are fresh");
        assert_eq!(left.last(), Some(&0), "and go after 64 idle frames and one sweep");
    });
}

/// (`--probe-aim-rays`; aim_tests.rs holds the plan's rules)
#[path = "aim_card_tests.rs"]
mod aim_card;

#[test]
fn lumen_world_cache_single_writer_and_full_bucket_gpu() {
    let source = lumen::hit_cache::part("place");
    let body = |name: &str| {
        let start = source.find(name).unwrap();
        let end = start + source[start..].find("
}").unwrap() + 2;
        &source[start..end]
    };
    // Exercise the zero and one outputs of the permutation together,
    // without depending on the frame on which a particular ray has them.
    let shader = String::from(r#"
const LH_BUCKET = 8u;
const LH_NONE = 0xffffffffu;
@group(0) @binding(0) var<storage,read_write> lh_tags: array<atomic<u32>>;
fn lh_frame() -> u32 { return 0u; }
fn lh_ray(at:u32) -> u32 { return at; }
fn rt_pcg(v:u32) -> u32 { return v; }
"#) + body("fn lh_rank(") + "
" + body("fn lh_place(") + r#"
@compute @workgroup_size(16)
fn furnace(@builtin(workgroup_id) group:vec3u, @builtin(local_invocation_index) lane:u32) {
    if (group.x != 0u) { return; }
    // A hole after the sweep precedes a live key. Reuse that key first.
    if (lane == 0u) {atomicStore(&lh_tags[7],8u);}
    storageBarrier();
    let key = lane / 2u + 1u;
    let slot = lh_place(vec2u(0u,key));
    let rank = lh_rank(lane);
    atomicMax(&lh_tags[8u+slot],rank);
    storageBarrier();
    if (rank == atomicLoad(&lh_tags[8u+slot])) {atomicAdd(&lh_tags[16u+slot],1u);}
    if (lane == 0u && lh_place(vec2u(0u,9u)) == LH_NONE) {atomicStore(&lh_tags[24],1u);}
}
"#;
    let Some(rows) = crate::metal_energy_tests::read_grid(shader, 4, 1) else { return; };
    let mut keys = rows[0].map(f32::to_bits);
    assert_eq!(keys[7], 8);
    keys.sort_unstable();
    assert_eq!(keys, [1,2,3,4,5,6,7,8]);
    assert_eq!(rows[2].map(f32::to_bits), [1;8]);
    assert_eq!(rows[3][0].to_bits(), 1);
}

#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_world_cache_cold_warm_and_cut_gpu() {
    play(false, 0., |p| {
        let cells = p.gather(Some(TestMode::Cells));
        let reference = p.gather(Some(TestMode::AllInFull));
        let counts = |frame: &Frame| frame.lit.map(|n| n.unwrap()[0]);
        let total = |hits: [u32; 2]| hits[0] + hits[1];
        let run = |gi: &RtGi, frame| p.frame(gi, Surface::Axes, frame);
        let grid = |frame| cells.hit_cells().unwrap().for_grid(Some((frame, true))).is_some();
        assert!(!grid(1));
        let first = run(&cells, 1);
        assert!(grid(1));
        // This fixture submits the wave kernels directly, without a full GI gather.
        assert!(lumen::hit_cache::grid_lookup(&cells).is_none());
        let reads = |gi: &RtGi| gi.hit_cells().unwrap().reads().into_iter().flatten().collect::<Vec<_>>();
        let cold = counts(&first);
        let first_reads = reads(&cells);
        assert!(first_reads.iter().any(|r| r[1] > 0));
        assert!(first_reads.iter().all(|r| r[0] == 1 && r[3] == 0));
        let mut prior = 0;
        let mut warm = 0;
        let mut full = 0;
        for frame in 2..=24 {
            let now = run(&cells, frame);
            if frame >= 17 {
                for [tag, _, _, retained] in reads(&cells) {
                    assert_eq!(tag, frame);
                    prior += retained;
                }
                warm += total(counts(&now));
                full += total(counts(&run(&reference, frame)));
            }
        }
        assert!(total(cold) > 0 && full > 0 && warm * 2 < full);
        assert!(grid(24) && !grid(1));
        let reset = run(&cells, 1);
        assert!(grid(1) && !grid(24));
        assert!(prior > 0, "no ray consumed earlier light");
        assert!(reads(&reference).is_empty(), "all-in-full has no cell reads");
        assert!(reads(&cells).iter().all(|r| r[3] == 0));
        assert_eq!(cold, counts(&reset));
        assert!(first.atlas == reset.atlas);
        first.out.assert_same(&reset.out, (SIZE.0 / 2, SIZE.1 / 2), "cold after a cut");
        eprintln!("world cache cold {cold:?}, warm {warm}/{full} hits lit over 8 frames, reset {:?}", counts(&reset));
    });
}

#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_world_cache_editor_move_and_removal_match_cold_light_gpu() {
    use crate::sky::GpuLight;
    let mut ran = false;
    play_with_light(false, 0., |p, lights, count| {
        ran = true;
        let live = p.gather(Some(TestMode::Cells));
        let cold = p.gather(Some(TestMode::Cells));
        let lamp = GpuLight {
            pos: [1., 4., 3.], intensity: 80., color: [1., 0.35, 0.1], range: 12.,
            dir: [0., -1., 0.], cos_outer: -2., cos_inner: -1., kind: 2,
            ..Default::default()
        };
        let moved = GpuLight { pos: [-4., 4., 3.], ..lamp };
        let upload = |source: Option<GpuLight>| {
            if let Some(light) = source {
                p.ctx.queue.write_buffer(lights, 0, bytemuck::bytes_of(&light));
            }
            // Removal leaves stale buffer bytes behind just as the editor does.
            p.ctx.queue.write_buffer(count, 0, &u32::from(source.is_some()).to_ne_bytes());
        };
        let run = |frame: u32, source: Option<GpuLight>| {
            upload(source);
            let cells = live.hit_cells().unwrap();
            let mut enc = p.ctx.device.create_command_encoder(&Default::default());
            cells.editor_sources(&mut enc, GpuLight::editor_sources(source.into_iter().collect()));
            p.ctx.queue.submit([enc.finish()]);
            p.frame(&live, Surface::Axes, frame)
        };
        let mut prior = Some(lamp);
        let mut frame = 0;
        for next in [Some(moved), None] {
            let mut retained = 0;
            for _ in 0..18 {
                frame += 1;
                run(frame, prior);
                retained += live.hit_cells().unwrap().reads().iter().flatten().map(|r| r[3]).sum::<u32>();
            }
            assert!(retained > 0, "identical submissions never warmed the table");
            frame += 1;
            // The reference's frame gap (or repeated number) forces a cold
            // table, with the exact same rays and seed on either side of the edit.
            let before = p.frame(&cold, Surface::Axes, frame);
            upload(next);
            let after = p.frame(&cold, Surface::Axes, frame);
            assert!(before.atlas != after.atlas, "the lamp did not affect a traced receiver");
            let changed = run(frame, next);
            let reads = live.hit_cells().unwrap().reads();
            assert!(reads.iter().flatten().any(|r| r[1] > 0));
            assert!(reads.iter().flatten().all(|r| r[0] == frame && r[3] == 0));
            assert!(changed.atlas == after.atlas, "the first edited atlas retained old light");
            changed.out.assert_same(&after.out, (SIZE.0 / 2, SIZE.1 / 2), "edited gather vs cold");
            prior = next;
        }
    });
    assert!(ran, "requires a hardware ray-query adapter");
}

#[test]
fn lumen_world_cache_rejects_completed_and_pending_copies_on_a_cut_gpu() {
    play(false, 0., |p| {
        let gi = p.gather(Some(TestMode::Cells));
        let cells = gi.hit_cells().unwrap();
        let view = p.view(&gi, &inputs(Surface::Axes, SIZE, 1, p.vp), 1);
        // Hold both sets of targets across cuts, as normal play does.
        let sets = Sets::new(&view, &gi);
        let first = sets.run(&view, p.cache.sample_bind_group(), 1);
        assert!(first.lit.iter().all(Option::is_some));
        assert!(cells.reads().iter().flatten().any(|r| r[1] > 0));
        let waves = Sets::waves(&gi);
        let list = gi.fallback_list.as_ref().unwrap();
        let expect_no_reads = |enc: &mut wgpu::CommandEncoder| {
            assert_eq!(waves.observe(enc, &sets.probes), None);
            assert_eq!(list.observe_hits(enc, &sets.listed), None);
            assert_eq!(cells.reads(), [None, None]);
        };
        let cut = |enc: &mut wgpu::CommandEncoder| {
            cells.begin(enc, 1);
            waves.reset(enc, &sets.probes);
            list.reset(enc, &sets.listed);
            expect_no_reads(enc);
        };
        // Complete the last read. Then encode two cuts before submitting
        // so the second one races a copy whose callback cannot yet run.
        let _ = read_texture(&p.ctx, &view.probes.atlas);
        let mut enc = p.ctx.device.create_command_encoder(&Default::default());
        cut(&mut enc);
        cut(&mut enc);
        p.ctx.queue.submit([enc.finish()]);
        let _ = read_texture(&p.ctx, &view.probes.atlas);
        // The empty counts copied at the first cut are still from the
        // wrong scene. Returning Some([0, 0]) would relabel that copy.
        let mut enc = p.ctx.device.create_command_encoder(&Default::default());
        expect_no_reads(&mut enc);
        p.ctx.queue.submit([enc.finish()]);
        let _ = read_texture(&p.ctx, &view.probes.atlas);
        let again = sets.run(&view, p.cache.sample_bind_group(), 1);
        assert_eq!(again.lit, first.lit);
        assert_eq!(again.atlas, first.atlas);
        assert!(cells.reads().iter().flatten().any(|r| r[1] > 0));
    });
}

#[test]
fn lumen_world_cache_rejects_an_edited_static_owner_gpu() {
    play(false, 0., |p| {
        use wgpu::BufferUsages as U;
        let gi = p.gather(Some(TestMode::Cells));
        let cells = gi.hit_cells().unwrap();
        let sample = p.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hit cell witness"), size: 8,
            usage: U::COPY_DST | U::COPY_SRC, mapped_at_creation: false,
        });
        let begin = |frame, owner| {
            let mut enc = p.ctx.device.create_command_encoder(&Default::default());
            cells.begin_world(&mut enc, frame, Some(owner));
            for (i, table) in cells.table().iter().enumerate() {
                enc.copy_buffer_to_buffer(table, 0, &sample, 4 * i as u64, 4);
            }
            p.ctx.queue.submit([enc.finish()]);
            read_buffer(&p.ctx, &sample)
        };
        assert_eq!(begin(1, 7), [0; 8]);
        for table in cells.table() {
            p.ctx.queue.write_buffer(table, 0, &[1; 4]);
        }
        assert_eq!(begin(2, 7), [1; 8]);
        assert_eq!(begin(3, 8), [0; 8]);
    });
}
