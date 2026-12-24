//! `--reflect-waves` against the one kernel, bit for bit, over the traced scene
//! of `rt_scene::exact_tests`: walls, an alpha cutout, foliage lace, moved
//! foliage and figure instances, the sea, the screen route and rays that miss.
use super::*;
use crate::look::{self, ShaderFeatures};
use crate::rt_gi;
use crate::rt_gi::lumen::speed::gpu::{draw_depth, encode_normal, hash, random_normal, read_texture, waves as gather, write_texture};
use crate::rt_gi::lumen::{screen, speed};
use crate::rt_reflect::{RtRefl, RtReflect, source_with_hemisphere, with_lumen_reflections};
use crate::rt_scene::exact_tests::visibility::{Scene, scene_lit};
use glam::{Mat4, Vec3};
use wgpu::BindingResource::TextureView as T;
use wgpu::{TextureFormat as F, TextureUsages as U};

fn plain() -> ShaderFeatures {
    ShaderFeatures { rt_reflect: true, clear_water: true, wave_optics: true, stable_reflections: true, physical_materials: true, ..gather::features() }
}

/// As play launches.
pub(in crate::rt_reflect) fn play() -> ShaderFeatures {
    ShaderFeatures {
        rt_reflect: true, clear_water: true, wave_optics: true, stable_reflections: true, physical_materials: true,
        glass_rt: true, ..gather::play_features()
    }
}

pub(in crate::rt_reflect) fn launch<R>(f: ShaderFeatures, on_screen: bool, body: impl FnOnce() -> R) -> R {
    look::with_shader_features(f, || with_lumen_reflections(true, || {
        rt_gi::with_lumen_screen_trace(on_screen, || speed::with_test_experiments(true, body))
    }))
}

/// Every kernel's text in the launch permutations, without a device.
#[test]
fn lumen_reflect_wave_sources_validate() {
    use wgpu::naga;
    let least = ShaderFeatures { rt_reflect: true, surface_lighting: true, ..ShaderFeatures::NONE };
    for f in [least, plain(), play(), ShaderFeatures { cinematic_reflections: true, ..play() }] {
        for on_screen in [false, true] {
            // (`--car-sharp-reflections`) the skip of a ray's own copy is in the text both read
            launch(f, on_screen, || for late in [false, true] {
                // (`--mirror-shell-late`) the line the waves cut at is then another
                crate::ray_guards::with_shell_late(late, || for (hemisphere, sharp) in [(false, false), (true, false), (false, true), (true, true)] {
                    let source = crate::rt_reflect::mirror::with_enabled(sharp, || source_with_hemisphere(hemisphere));
                    for (name, text) in [("rays", rays(&source)), ("hits", light(&source, false)),
                        ("misses", light(&source, true)), ("rest", rest(&source))] {
                        let module = naga::front::wgsl::parse_str(&text).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&text)));
                        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                            .validate(&module).unwrap_or_else(|e| panic!("{name}: {e:?}"));
                    }
                });
            });
        }
    }
}

const SIZE: (u32, u32) = (192, 128);
const HALF: (u32, u32) = (SIZE.0 / 2, SIZE.1 / 2);

fn half_float(v: f32) -> u16 { eo_water::field::to_half_three(v.into()) }

/// Which kernels trace.
#[derive(Clone, Copy)]
pub(in crate::rt_reflect) enum How<'a> {
    One,
    Waves,
    /// The waves with the hits lit from these.
    Cells(&'a crate::rt_gi::lumen::hit_cache::Cells),
}

/// The receivers' roughness in blocks, negative on lakes.
const ROUGH: [f32; 12] = [0., 0.0005, 0.02, 0.05, 0.12, 0.2, 0.35, 0.5, 0.58, 0.7, -0.05, -0.2];

fn rough_at(x: u32, y: u32, seed: u32) -> f32 { ROUGH[(hash(x / 6 + 131 * (y / 6) + seed) % 12) as usize] }

/// One G-buffer and what else the trace binds.
pub(in crate::rt_reflect) struct View<'a> {
    seed: u32,
    ctx: &'a crate::GpuContext,
    pass: &'a RtReflect,
    bg: &'a wgpu::BindGroup,
    frame: wgpu::BindGroup,
    pub targets: crate::rt_reflect::Targets,
    vp: Mat4,
}

impl<'a> View<'a> {
    pub(in crate::rt_reflect) fn new(ctx: &'a crate::GpuContext, pass: &'a RtReflect, bg: &'a wgpu::BindGroup, vp: Mat4, seed: u32) -> Self {
        let (d, q) = (&ctx.device, &ctx.queue);
        let pixels = || (0..SIZE.1).flat_map(|y| (0..SIZE.0).map(move |x| (x, y)));
        let z = |dist: f32| vp.project_point3(Vec3::new(0., 0., -dist)).z;
        let upload = |label, format, bytes: &[u8]| {
            let view = rt_gi::target(d, label, SIZE, format, U::COPY_DST);
            write_texture(q, &view, bytes);
            view
        };
        // Blocks that share a surface, as in a picture, and a class per pixel.
        let normals: Vec<u32> = pixels().map(|(x, y)| {
            let n = random_normal(x / 24 + 64 * (y / 24) + seed);
            encode_normal(n, [1, 2, 2, 2, 2, 2, 3, 0][(hash(x / 4 + 97 * (y / 4) + seed) % 8) as usize])
        }).collect();
        // Roughness in the alpha; the rest is the old reflection.
        let finish: Vec<u16> = pixels().flat_map(|(x, y)| [0.1, 0.2, 0.3, rough_at(x, y, seed)].map(half_float)).collect();
        let response: Vec<u32> = pixels().map(|(x, y)| hash(x / 8 + 53 * (y / 8) + seed).wrapping_mul(0x0101_0107)).collect();
        let distance: Vec<f32> = pixels().map(|(x, y)| z(1. + (hash(x / 20 + 97 * (y / 12) + seed) % 8) as f32 * 0.4)).collect();
        let gn = upload("normal", F::Rgb10a2Unorm, bytemuck::cast_slice(&normals));
        let gc = upload("finish", F::Rgba16Float, bytemuck::cast_slice(&finish));
        let gd = upload("response", F::Rgba8Unorm, bytemuck::cast_slice(&response));
        let colour: Vec<u16> = (0..SIZE.0 * SIZE.1 * 4).map(|i| half_float((hash(i) % 1000) as f32 / 500.)).collect();
        let sky = upload("sky", F::Rgba16Float, bytemuck::cast_slice(&colour));
        let depth = rt_gi::target(d, "depth", SIZE, crate::DEPTH_FORMAT, U::RENDER_ATTACHMENT);
        draw_depth(ctx, &depth, &distance);
        let depths = screen::Depths::new(d);
        let mut enc = d.create_command_encoder(&Default::default());
        depths.encode(&mut enc, &depth, SIZE, None, None, None);
        depths.capture_opaque(&mut enc, &sky);
        let traced = depths.encode(&mut enc, &depth, SIZE, None, None, None);
        q.submit([enc.finish()]);
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default()
        });
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let mut entries = vec![
            entry(0, pass.uni_buf.as_entire_binding()), entry(1, T(&depth)), entry(2, T(&gn)), entry(3, T(&gc)),
            entry(4, T(&gd)), entry(5, T(&sky)), entry(6, T(&sky)), entry(7, wgpu::BindingResource::Sampler(&sampler)),
            entry(8, T(&sky)), entry(9, T(&sky)),
        ];
        if let Some(dummy) = &pass.hybrid_dummies {
            entries.extend([entry(10, T(dummy)), entry(11, wgpu::BindingResource::Sampler(&sampler))]);
        }
        if pass.screen_fallback.is_some() { entries.extend(traced.entries(12)); }
        let frame = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pass.bgl_frame, entries: &entries });
        Self { seed, ctx, pass, bg, frame, targets: pass.make_targets(HALF, SIZE, false), vp }
    }

    /// The roughness of every receiver traced.
    pub(in crate::rt_reflect) fn roughness(&self) -> Vec<f32> {
        (0..HALF.1).flat_map(|y| (0..HALF.0).map(move |x| (x, y))).map(|(x, y)| rough_at(2 * x, 2 * y, self.seed)).collect()
    }

    /// The sample, its geometry and its direction.
    pub(in crate::rt_reflect) fn trace(&self, frame: u32, how: How<'_>) -> [Vec<u8>; 3] {
        let (c, eye) = (self.pass.config, gather::EYE);
        let u = RtRefl {
            cam: [eye.x, eye.y, eye.z, frame as f32],
            fwd: [0., 0., -1., 60.],
            prev_vp: (self.vp * Mat4::from_translation(-eye)).to_cols_array_2d(),
            prev_cam: [eye.x, eye.y, eye.z, 1.],
            prev_fwd: [0., 0., -1., 0.],
            prev_height: [0., 0., 0., frame as f32],
            params: [c.origin_m, c.origin_per_m, c.hit_sky, c.max_frames],
            limits: [c.fade_start_m, c.fade_end_m, c.max_rough, c.clamp],
            sky_flags: [1., 1., 1., 0.],
            atmo_gain: [0.5, 0.6, 0.7, 0.8],
            sky_weather: [0., 0.2, 1., 1.],
            size: [HALF.0, HALF.1, SIZE.0, SIZE.1],
            far_city: [0.; 4],
            gates: [0; 4],
        };
        self.ctx.queue.write_buffer(&self.pass.uni_buf, 0, bytemuck::bytes_of(&u));
        let p = (frame % 2) as usize;
        let groups = (HALF.0.div_ceil(8), HALF.1.div_ceil(8));
        let kernels = self.pass.waves.as_ref().expect("the waves");
        let held = self.targets.waves.as_ref().expect("their buffers");
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        if !matches!(how, How::One) { held.reset(&mut enc); }
        if let How::Cells(cells) = how { cells.begin(&mut enc, frame); }
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, self.bg, &[]);
            pass.set_bind_group(1, &self.frame, &[]);
            if let Some(cache) = &self.pass.bounce_cache { pass.set_bind_group(3, cache, &[]); }
            if !matches!(how, How::One) {
                kernels.dispatch(&mut pass, held, p, groups, matches!(how, How::Cells(_)));
            } else {
                pass.set_pipeline(&self.pass.trace);
                pass.set_bind_group(2, &self.targets.trace[p], &[]);
                pass.dispatch_workgroups(groups.0, groups.1, 1);
            }
        }
        self.ctx.queue.submit([enc.finish()]);
        let views = &self.targets.sampled.as_ref().expect("Lumen's reflections")[p];
        std::array::from_fn(|i| read_texture(self.ctx, &views[i]))
    }

    /// Static, moving and sea hits, misses, rays the screen answered and
    /// receivers left to the one kernel, of the last run of the waves.
    fn kinds(&self, directions: &[u8]) -> [usize; 6] {
        let held = self.targets.waves.as_ref().unwrap();
        let list = gather::read_buffer(self.ctx, &held.list);
        let word = |bytes: &[u8], i: usize| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
        let [hits, misses, rest] = [0, 1, 2].map(|i| word(&list, i) as usize);
        let mut kinds = [0, 0, 0, misses, 0, rest];
        for ray in gather::read_buffer(self.ctx, &held.rays).chunks(48).take(hits) {
            let moving = word(ray, 0) & crate::rt_scene::RT_DYN_BIT != 0;
            kinds[if (word(ray, 4) >> 8) & 255 == 0 { 2 } else { usize::from(moving) }] += 1;
        }
        let sampled = directions.chunks(16).filter(|t| f32::from_le_bytes(t[12..].try_into().unwrap()) > 0.).count();
        kinds[4] = sampled.checked_sub(hits + misses).expect("a listed ray without a direction");
        kinds
    }
}

#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_reflect_waves_match_the_one_kernel_gpu() {
    let camera = crate::camera::Camera::new(gather::EYE, 0., 0., 1.6);
    let vp = camera.view_proj_rel();
    // The path with the world's radiance cache, and without it.
    let cached = ShaderFeatures { dynamic_lighting: true, radiance_cache: true, ..plain() };
    for (name, f) in [("no cache", plain()), ("cache", cached)] {
        let Some(ctx) = crate::rt_scene::test_context() else {
            eprintln!("SKIP: no ray-query adapter");
            return;
        };
        launch(f, true, || {
            let Scene { ctx, scene, bg } = scene_lit(ctx, &[[0.; 16]], &gather::look_uniform(vp), true);
            let cache = f.radiance_cache.then(|| crate::radiance_cache::RadianceCache::new(&ctx.device, &scene));
            let pass = RtReflect::new_with_cache(&ctx.device, &ctx.queue, &scene, cache.as_ref(), None);
            let mut kinds = [0; 6];
            for seed in [1, 1001, 2001] {
                let view = View::new(&ctx, &pass, &bg, vp, seed);
                for frame in [2, 5, 8] {
                    let was = view.trace(frame, How::One);
                    // Another frame's result, so that a texel the waves leave
                    // out cannot pass.
                    let other = view.trace(frame + 6, How::One);
                    assert!(was != other, "the frames' rays differ");
                    let now = view.trace(frame, How::Waves);
                    for ((a, b), what) in was.iter().zip(&now).zip(["radiance", "geometry", "direction"]) {
                        let texel = a.len() / (HALF.0 * HALF.1) as usize;
                        let differ: Vec<usize> = (0..a.len() / texel)
                            .filter(|&i| a[i * texel..(i + 1) * texel] != b[i * texel..(i + 1) * texel]).collect();
                        assert!(differ.is_empty(), "{name} seed {seed} frame {frame}: {what} differs at {} of {} texels, first {:?}",
                            differ.len(), a.len() / texel, differ.first().map(|&i| (i as u32 % HALF.0, i as u32 / HALF.0)));
                    }
                    for (sum, n) in kinds.iter_mut().zip(view.kinds(&now[2])) { *sum += n; }
                }
            }
            eprintln!("reflection waves, {name}: static {} moving {} sea {} misses {} screen {} rest {}",
                kinds[0], kinds[1], kinds[2], kinds[3], kinds[4], kinds[5]);
            assert!(kinds.iter().all(|&n| n > 0), "every kind of ray");
        });
    }
}

/// The play launch's features build every kernel with the radiance cache bound.
#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_reflect_waves_play_pipelines_build_gpu() {
    let Some(ctx) = crate::rt_scene::test_context() else {
        eprintln!("SKIP: no ray-query adapter");
        return;
    };
    let vp = crate::camera::Camera::new(gather::EYE, 0., 0., 1.6).view_proj_rel();
    launch(play(), true, || {
        let Scene { ctx, scene, .. } = scene_lit(ctx, &[[0.; 16]], &gather::look_uniform(vp), true);
        let cache = crate::radiance_cache::RadianceCache::new(&ctx.device, &scene);
        let pass = RtReflect::new_with_cache(&ctx.device, &ctx.queue, &scene, Some(&cache), None);
        assert!(pass.waves.is_some());
    });
}
