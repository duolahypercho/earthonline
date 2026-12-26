//! `--ray-waves` against the one kernel, bit for bit, over the traced scene of
//! `rt_scene::exact_tests`: walls, an alpha cutout, foliage lace, moved foliage
//! and figure instances, the sea, the screen route and rays that miss.
use super::*;
use crate::rt_scene::exact_tests::visibility::{Scene, scene_lit};

pub(crate) const EYE: Vec3 = Vec3::new(1., 2., 4.);

pub(crate) fn look_uniform(vp: Mat4) -> Vec<f32> {
    let mut uniform = vec![0f32; look::LOOK_UNIFORM_BYTES / 4];
    uniform[0..4].copy_from_slice(&[0.4, 0.8, 0.4, 2.]);
    uniform[4..8].copy_from_slice(&[2., 1.8, 1.5, 1.]);
    uniform[16..20].copy_from_slice(&[0.75, 0.125, 0.125, 0.]);
    uniform[20..24].copy_from_slice(&[0.125, 0.125, 0.75, 0.]);
    let inv = look::SAMPLE_INV_VP as usize / 4;
    uniform[inv..inv + 16].copy_from_slice(&vp.inverse().to_cols_array());
    // The screen trace projects its rays with this. Left zero, it rejects
    // every ray at its origin and no stored ray is ever the screen's.
    let rel = view_proj_rel_offset() / 4;
    uniform[rel..rel + 16].copy_from_slice(&vp.to_cols_array());
    uniform
}

/// Where `Look.view_proj_rel` lies, read from the WGSL the trace compiles.
fn view_proj_rel_offset() -> usize {
    use wgpu::naga;
    let module = naga::front::wgsl::parse_str(&rt_gi::lumen_source(true, false)).expect("trace source");
    module.types.iter()
        .filter(|(_, t)| t.name.as_deref() == Some("Look"))
        .find_map(|(_, t)| match &t.inner {
            naga::TypeInner::Struct { members, .. } => members.iter()
                .find(|m| m.name.as_deref() == Some("view_proj_rel")).map(|m| m.offset as usize),
            _ => None,
        })
        .expect("Look.view_proj_rel")
}

pub(crate) fn features() -> ShaderFeatures {
    ShaderFeatures {
        rt_gi: true, rt_refine: true, surface_lighting: true, source_lighting: true, trace_authored: true,
        park_aaa: true, enclosed_light: true, ..ShaderFeatures::NONE
    }
}

/// As play launches: without `--enclosed-light`.
pub(crate) fn play_features() -> ShaderFeatures {
    ShaderFeatures {
        radiance_cache: true, light_field: true, dynamic_lighting: true, interior_pbr: true,
        interior_volumes: true, supermarket: true, rt_interior_emitters: true, underwater_gi_atten: true,
        hybrid_reflect: true, enclosed_light: false, ..features()
    }
}

fn launch<R>(body: impl FnOnce() -> R) -> R {
    rt_gi::with_lumen_screen_probes(true, || rt_gi::with_lumen_probe_visibility(true, || {
        rt_gi::with_rt_screen_trace(true, || rt_gi::with_lumen_screen_trace(true, || {
            lumen::isolated::with_test_samples(true, || {
                lumen::speed::with_test_experiments(true, || crate::rt_waves::with_test_waves(body))
            })
        }))
    }))
}

/// The stored rays by kind: screen, miss, static hit, moving hit.
fn kinds(bytes: &[u8]) -> [usize; 4] {
    let mut count = [0; 4];
    for ray in bytes.chunks(48) {
        let word = |i: usize| u32::from_le_bytes(ray[4 * i..4 * i + 4].try_into().unwrap());
        let (custom, hit) = (word(0), word(4));
        match (hit & 255, (hit >> 8) & 255) {
            (1, _) => count[0] += 1,
            (2, 0) => count[1] += 1,
            (2, _) => count[2 + usize::from(custom & crate::rt_scene::RT_DYN_BIT != 0)] += 1,
            _ => {}
        }
    }
    count
}

pub(crate) fn read_buffer(ctx: &crate::GpuContext, buffer: &wgpu::Buffer) -> Vec<u8> {
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None, size: buffer.size(), mapped_at_creation: false,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    });
    let mut enc = ctx.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    ctx.queue.submit([enc.finish()]);
    crate::read_mapped(ctx, &staging).unwrap()
}

impl View<'_> {
    /// The atlas from the probe ray and shade kernels, over an atlas first
    /// filled with another value.
    fn probe_waves(&self, waves: &lumen::waves::ProbeWaves, targets: &lumen::waves::ProbeTargets, cull: bool) -> Vec<u8> {
        let tex = self.probes.atlas.texture();
        let grid = (self.size.0.div_ceil(16), self.size.1.div_ceil(16));
        let filled = vec![0x3cu8; (tex.width() * tex.height() * 8) as usize];
        write_texture(&self.ctx.queue, &self.probes.atlas, &filled);
        let mut enc = self.ctx.device.create_command_encoder(&Default::default());
        waves.reset(&mut enc, targets);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, self.bg, &[]);
            pass.set_bind_group(1, &self.frame, &[]);
            waves.dispatch(&mut pass, targets, cull, grid);
        }
        self.ctx.queue.submit([enc.finish()]);
        assert_eq!((tex.width(), tex.height()), (grid.0 * 8, grid.1 * 8));
        read_texture(self.ctx, &self.probes.atlas)
    }
}

fn same_texels(a: &[u8], b: &[u8], case: &str) {
    assert_eq!(a.len(), b.len(), "{case}");
    let differ: Vec<usize> = (0..a.len() / 8).filter(|&i| a[i * 8..i * 8 + 8] != b[i * 8..i * 8 + 8]).collect();
    assert!(differ.is_empty(), "{case}: atlas differs at {} texels, first {:?}", differ.len(), differ.first());
}

#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_ray_waves_match_the_one_kernel_gpu() {
    let mut camera = crate::camera::Camera::new(EYE, 0., 0., 1.6);
    let wide = camera.view_proj_rel();
    camera.fov_y_deg = 0.4;
    let narrow = camera.view_proj_rel();
    let size = (64, 48);
    for (fov, vp) in [("wide", wide), ("narrow", narrow)] {
        let Some(ctx) = crate::rt_scene::test_context() else {
            eprintln!("SKIP: no ray-query adapter");
            return;
        };
        look::with_shader_features(features(), || launch(|| {
            let Scene { ctx, scene, bg } = scene_lit(ctx, &[[0.; 16]], &look_uniform(vp), true);
            let gi = RtGi::new(&ctx.device, &ctx.queue, &scene);
            let pass = gi.probes.as_ref().unwrap();
            let waves = pass.waves.as_ref().expect("probe waves");
            let culled = pass.culled.as_ref().expect("culled trace");
            let list = gi.fallback_list.as_ref().expect("fallback list");
            let mut rays = [0; 4];
            let (mut empty, mut moved, mut screened) = (0, 0, 0);
            for surface in SURFACES {
                for frame in [0, 3, 6] {
                    let case = format!("{fov} {surface:?} frame {frame}");
                    let inputs = inputs(surface, size, frame, vp);
                    let mut view = View::bound(&ctx, &scene, &bg, &gi, size, &inputs);
                    view.eye = EYE;
                    view.set_frame(vp, frame);
                    let grid = (size.0.div_ceil(16), size.1.div_ceil(16));
                    // One set of buffers for both runs: a culled direction
                    // must overwrite the record the whole sphere left.
                    let targets = waves.targets(&ctx.device, &view.probes.atlas, grid).unwrap();
                    let was = view.trace(&pass.trace);
                    same_texels(&was, &view.probe_waves(waves, &targets, false), &case);
                    for (sum, n) in rays.iter_mut().zip(kinds(&read_buffer(&ctx, targets.rays_buffer()))) {
                        *sum += n;
                    }
                    let was_culled = view.trace(culled);
                    view.trace(&pass.trace);
                    same_texels(&was_culled, &view.probe_waves(waves, &targets, true), &format!("{case} culled"));
                    // The listed receivers, from the whole atlas.
                    view.trace(&pass.trace);
                    let listed_any = view.original().refused().0 > 0;
                    screened += usize::from(listed_any && view.screen_reaches(|| view.original().gather));
                    let old = view.original();
                    let entries = view.views();
                    let bound = std::array::from_fn(|p| entries[p].iter().map(|(binding, v)| wgpu::BindGroupEntry {
                        binding: *binding, resource: T(v),
                    }).collect::<Vec<_>>());
                    let listed = list.targets(&ctx.device, view.half, &bound, view.views(), view.size).unwrap();
                    let new = view.integrate(|enc| {
                        list.reset(enc, &listed);
                        let mut cp = enc.begin_compute_pass(&Default::default());
                        cp.set_bind_group(0, &bg, &[]);
                        cp.set_bind_group(1, &view.frame, &[]);
                        list.dispatch(&mut cp, &listed, 0, (view.half.0.div_ceil(8), view.half.1.div_ceil(8)));
                    });
                    old.assert_same(&new, view.half, &case);
                    let (refused, _) = old.refused();
                    empty += usize::from(refused == 0);
                    moved += refused;
                }
            }
            eprintln!("ray waves {fov}: probe rays screen {} miss {} static {} moving {}; {moved} receivers by waves, {empty} views with none",
                rays[0], rays[1], rays[2], rays[3]);
            assert!(rays.iter().all(|&n| n > 0), "every kind of stored ray");
            assert!(moved > 0);
            assert!(screened > 0, "no listed receiver accepted a screen hit");
        }));
    }
}

/// The play launch's features build every kernel with the radiance cache bound.
#[test]
#[ignore = "requires a hardware ray-query adapter"]
fn lumen_ray_waves_play_pipelines_build_gpu() {
    let Some(ctx) = crate::rt_scene::test_context() else {
        eprintln!("SKIP: no ray-query adapter");
        return;
    };
    let features = play_features();
    let vp = crate::camera::Camera::new(EYE, 0., 0., 1.6).view_proj_rel();
    look::with_shader_features(features, || launch(|| {
        rt_gi::with_lumen_surface_cache(true, || rt_gi::with_lumen_radiosity(true, || {
            crate::radiance_cache::with_lumen_radiance_cache(true, || {
                let scene = scene(&ctx, vp);
                let cache = crate::radiance_cache::RadianceCache::new(&ctx.device, &scene);
                let gi = RtGi::new_with_radiance_cache(&ctx.device, &ctx.queue, &scene,
                    Some(cache.sample_bind_group_layout()));
                assert!(gi.probes.as_ref().is_some_and(|p| p.waves.is_some()), "probe waves");
                assert!(gi.fallback_list.is_some(), "the fallback list and its waves");
            })
        }))
    }));
}

/// Both passes' rewrites in the launch permutations, without a device.
#[test]
fn lumen_ray_wave_sources_validate() {
    use wgpu::naga;
    let validate = |source: &str, entry: &str| {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module).unwrap_or_else(|e| panic!("{entry}: {e:?}"));
        assert!(module.entry_points.iter().any(|e| e.name == entry), "{entry}");
    };
    let play = play_features();
    let plain = ShaderFeatures { rt_gi: true, surface_lighting: true, ..ShaderFeatures::NONE };
    for f in [plain, features(), play, ShaderFeatures { enclosed_light: true, ..play }] {
        for on in [false, true] {
            look::with_shader_features(f, || rt_gi::with_lumen_screen_probes(true, || {
                rt_gi::with_lumen_probe_visibility(true, || rt_gi::with_rt_screen_trace(on, || {
                    rt_gi::with_lumen_screen_trace(on, || rt_gi::with_lumen_surface_cache(on, || {
                        rt_gi::with_lumen_radiosity(on, || crate::radiance_cache::with_lumen_radiance_cache(on, || {
                            lumen::isolated::with_test_samples(true, || {
                                use lumen::waves as w;
                                let trace = rt_gi::lumen_source(true, false);
                                validate(&w::probe_rays(&trace, false), "rt_trace");
                                validate(&w::probe_rays(&trace, true), "rt_trace");
                                validate(&w::probe_shade(&trace), "rt_wave_shade");
                                let integrate = rt_gi::lumen_source(false, false);
                                validate(&w::fallback_defer(&integrate), "rt_trace");
                                validate(&w::fallback_rays(&integrate), "rt_wave_rays");
                                validate(&w::fallback_shade(&integrate), "rt_wave_shade_rays");
                                if !f.light_field { return; }
                                use lumen::hit_cache as h;
                                for mode in [h::TestMode::Cells, h::TestMode::AllInFull] {
                                    h::with_test_mode(mode, || {
                                        for (rays, source) in [(&h::PROBES, &trace), (&h::RECEIVERS, &integrate)] {
                                            for (kernel, _, entry, text) in rays.kernels(source, false) {
                                                validate(&text, entry);
                                                // Play's launch asks the world cache through the hit's cell.
                                                let held = kernel == "light" && f.radiance_cache && f.dynamic_lighting;
                                                assert_eq!(text.contains("let rc_mb = lh_bounce("), held, "{kernel}");
                                            }
                                        }
                                    });
                                }
                            })
                        }))
                    }))
                }))
            }));
        }
    }
}

#[path = "hit_cache_tests.rs"]
mod hits;
