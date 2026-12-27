use super::*;
use crate::look::{ShaderFeatures, with_shader_features};
use crate::rt_gi::{self, lumen};

fn room() -> ShaderFeatures {
    ShaderFeatures {
        rt_gi: true, rt_reflect: true, rt_shadows: true, surface_lighting: true, dynamic_lighting: true, source_lighting: true,
        interior_volumes: true, interior_pbr: true, supermarket: true, light_field: true, radiance_cache: true,
        phys_sky: true, house_cycles_pbr: true, physical_materials: true, rt_refine: true,
        ..ShaderFeatures::NONE
    }
}

/// `body` with the gather as the launch has it.
fn gather<R>(body: impl FnOnce() -> R) -> R {
    with_shader_features(room(), || rt_gi::with_lumen_screen_probes(true, || rt_gi::with_lumen_probe_visibility(true, || {
        rt_gi::with_rt_screen_trace(true, || rt_gi::with_lumen_screen_trace(true, || rt_gi::with_lumen_surface_cache(true, || {
            rt_gi::with_lumen_radiosity(true, || crate::radiance_cache::with_lumen_radiance_cache(true, || {
                lumen::isolated::with_test_samples(true, || lumen::jitter::with(true, || lumen::probe_filter::with(true, body)))
            }))
        })))
    })))
}

fn validate(source: &str, entry: &str) {
    use wgpu::naga;
    let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{entry}: {}", e.emit_to_string(source)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module).unwrap_or_else(|e| panic!("{entry}: {}", e.emit_to_string(source)));
    assert!(module.entry_points.iter().any(|e| e.name == entry), "{entry}");
}

/// The names the switch brings into a text. (The weathering has functions called `wr_run` and `wr_seam` too.)
const OURS: [&str; 5] = ["openings_n", "wr_side(", "wr_left(", "wr_light(", "struct WrLight"];

#[test]
fn room_window_rays_off_leaves_every_text_and_the_atlas_as_they_were() {
    gather(|| {
        with(false, || {
            for trace in [true, false] {
                let text = rt_gi::lumen_source(trace, false);
                assert!(OURS.iter().all(|name| !text.contains(name)));
                // (nothing else in the text goes by these names, and all of it is there with the switch)
                let text = with(true, || rt_gi::lumen_source(trace, false));
                assert!(text.contains(OURS[0]) && OURS.iter().any(|name| name.ends_with('(') && text.contains(name)));
            }
            assert_eq!(atlas_size((960, 544)), (960, 544));
            assert_eq!(uniform().0, [0.0; 4]);
        });
        with(true, || assert_eq!(atlas_size((960, 544)), (960, 612)));
        // the rays need to know how far a probe's ray went
        with(true, || lumen::probe_filter::with(false, || assert!(!built() && !rt_gi::lumen_source(true, false).contains(OURS[0]))));
    });
}

/// Every kernel made of the probe trace or of the gather still composes and is valid, and the new one is.
#[test]
fn room_window_rays_kernels_validate() {
    gather(kernels);
}

/// As a running game has them: with every edit a lab's toggle may ask for.
#[test]
fn room_window_rays_kernels_validate_in_a_lab() {
    crate::lab::with_lab(|| {
        gather(|| {
            for cloth in [false, true] {
                crate::thin_cloth::with(cloth, || {
                    let text = with(true, || rt_gi::lumen_source(false, false));
                    assert!(text.contains("wr_light(lp_used(stencil), n,"));
                    let aimed = with(true, || kernel(&rt_gi::lumen_source(true, false)));
                    assert_eq!(aimed.contains("if (tl_ratio(px) > 0. || !(wr.weight > 0.))"), cloth);
                    kernels();
                });
            }
        });
    });
}

fn kernels() {
    use lumen::{history, speed, waves, wide};
    with(true, || {
        let trace = rt_gi::lumen_source(true, false);
        let gather = rt_gi::lumen_source(false, false);
        validate(&kernel(&trace), "rt_trace");
        validate(&trace, "rt_trace");
        validate(&speed::culled_trace(trace.clone()), "rt_trace");
        validate(&waves::probe_rays(&trace, true), "rt_trace");
        let shade = waves::probe_shade(&trace);
        assert_eq!(shade.matches("wr_left(world, o, d, lp_hit_t)) { irr = vec3f(0.); }").count(), 1);
        validate(&shade, "rt_wave_shade");
        for (_, _, entry, source) in [false, true].into_iter().flat_map(|regions| lumen::hit_cache::PROBES.kernels(&trace, regions)) {
            validate(&source, entry);
        }
        validate(&gather, "rt_trace");
        validate(&history::source(gather.clone()), "rt_temporal");
        let listing = speed::deferring_integrate(gather.clone());
        validate(&listing, "rt_trace");
        validate(&wide::source(&lumen::probe_share::source(&listing), 64), "rt_trace");
        validate(&speed::fallback_integrate(gather.clone()), "rt_fallback");
        validate(&waves::fallback_defer(&gather), "rt_trace");
        validate(&waves::fallback_rays(&gather), "rt_wave_rays");
        validate(&waves::fallback_shade(&gather), "rt_wave_shade_rays");
        if let Some(prepare) = waves::list_prepare(&gather) {
            validate(&prepare, "lo_prepare");
            validate(&waves::list_rays(&gather), "rt_wave_rays");
        }
    });
}

/// The shader's fields and the buffer's are the same bytes, in the same places.
#[test]
fn room_window_rays_table_is_what_the_shader_reads() {
    gather(|| with(true, || {
        let source = rt_gi::lumen_source(true, false);
        let module = wgpu::naga::front::wgsl::parse_str(&source).unwrap();
        let (_, ty) = module.types.iter().find(|(_, t)| t.name.as_deref() == Some("RtWaterParams")).unwrap();
        let wgpu::naga::TypeInner::Struct { members, span } = &ty.inner else { panic!("a struct") };
        let at = |name: &str| members.iter().find(|m| m.name.as_deref() == Some(name)).unwrap().offset;
        let (n, table) = crate::rt_scene::water_params_layout();
        assert_eq!((at("openings_n") as usize, at("openings") as usize, *span as usize), (n, table, table + MOST * std::mem::size_of::<Opening>()));
    }));
}

/// One ray's mean over the picks and the points is the light all openings send in, and what the
/// other rays lose is the same light: here for two windows seen from a wall, one half hidden.
#[test]
fn room_window_rays_bring_the_openings_light_once() {
    let corners = [[0.0, 0.0], [7.4, 0.0], [0.0, 14.3], [7.4, 14.3]];
    // a front window (the room towards +z) and a side one (towards -x)
    let two = [opening([4.8, 1.5, 0.3], 1.9, 1.0, [0.0, 1.0], &corners), opening([7.3, 1.6, 6.0], 0.6, 0.5, [-1.0, 0.0], &corners)];
    let p = [3.0f32, 1.4, 12.0];
    let n = [0.0f32, 0.0, -1.0];
    let light = |k: usize, at: [f32; 3]| if k == 0 { if at[0] > 4.0 { 0.0 } else { 3000.0 } } else { 800.0f32 };
    let side = |o: &Opening| {
        let w = o[1][0].hypot(o[1][1]);
        let u = [o[1][0] / w, 0.0, o[1][1] / w];
        let inward = [u[2], 0.0, -u[0]];
        let r: Vec<f32> = (0..3).map(|i| p[i] - o[0][i]).collect();
        let off = r[0] * inward[0] + r[2] * inward[2];
        let r2 = r.iter().map(|x| x * x).sum::<f32>();
        (w, u, inward, 4.0 * w * o[0][3] * off / r2.powf(1.5), r2.sqrt())
    };
    // both are seen, and small enough to be aimed at
    assert!(two.iter().all(|o| (0.0..WIDE).contains(&side(o).3) && side(o).3 > 0.0));
    let looks: Vec<f32> = two.iter().map(|o| {
        let s = side(o);
        let facing: f32 = (0..3).map(|i| n[i] * (o[0][i] - p[i]) / s.4).sum();
        s.3 * (facing.max(0.0) + 0.15)
    }).collect();
    let total: f32 = looks.iter().sum();
    let m = 200;
    let (mut mean, mut truth) = (0.0f64, 0.0f64);
    for (k, o) in two.iter().enumerate() {
        let (w, u, inward, ..) = side(o);
        for i in 0..m * m {
            let (a, b) = (((i % m) as f32 + 0.5) / m as f32 * 2.0 - 1.0, ((i / m) as f32 + 0.5) / m as f32 * 2.0 - 1.0);
            let at = [o[0][0] + u[0] * w * a, o[0][1] + o[0][3] * b, o[0][2] + u[2] * w * a];
            let to: Vec<f32> = (0..3).map(|i| at[i] - p[i]).collect();
            let r2 = to.iter().map(|x| x * x).sum::<f32>();
            let d: Vec<f32> = to.iter().map(|x| x / r2.sqrt()).collect();
            let g = 4.0 * w * o[0][3] * (-(d[0] * inward[0] + d[2] * inward[2])).max(0.0) / r2;
            let nl = (n[0] * d[0] + n[1] * d[1] + n[2] * d[2]).max(0.0);
            truth += f64::from(light(k, at) * nl * g) / f64::from(m * m);
            // the pick's chance times what the shader weighs its ray by
            mean += f64::from(looks[k] / total) * f64::from(light(k, at) * nl * (g * total / looks[k])) / f64::from(m * m);
        }
    }
    assert!((mean / truth - 1.0).abs() < 1e-3 && truth > 1.0, "{mean} {truth}");
}

/// A wall point and a small far window, the same 65 rays a probe either way: the spread of what one
/// history of the probe holds (16 frames) from probe to probe, and its mean against the truth.
#[test]
fn room_window_rays_still_a_wall_points_spread() {
    // lp_direction (probe_trace.wgsl) with the frame's point in each cell (jitter.rs)
    let direction = |cell: usize, at: [f64; 2]| {
        let uv = [((cell % 8) as f64 + at[0]) * 0.25 - 1.0, ((cell / 8) as f64 + at[1]) * 0.25 - 1.0];
        let d = 1.0 - (uv[0].abs() + uv[1].abs());
        let r = 1.0 - d.abs();
        let phi = if r != 0.0 { std::f64::consts::FRAC_PI_4 * ((uv[1].abs() - uv[0].abs()) / r + 1.0) } else { 0.0 };
        let f = r * (2.0 - r * r).sqrt();
        [f * uv[0].signum() * phi.cos().abs(), f * uv[1].signum() * phi.sin().abs(), d.signum() * (1.0 - r * r)]
    };
    // the wall point at the origin looks along +z; a 1.9 x 1.2 m window 7 m off, and a room of one tone
    let (half, away, sky, room) = ([0.95, 0.6], 7.0, 3000.0, 30.0);
    let through = |d: [f64; 3]| d[2] > 0.0 && (d[0] * away / d[2]).abs() <= half[0] && (d[1] * away / d[2]).abs() <= half[1];
    // the window's irradiance on the point, by quadrature
    let m = 400;
    let mut truth_window = 0.0;
    for i in 0..m * m {
        let q = [((i % m) as f64 + 0.5) / m as f64 * 2.0 * half[0] - half[0], ((i / m) as f64 + 0.5) / m as f64 * 2.0 * half[1] - half[1]];
        let r2 = q[0] * q[0] + q[1] * q[1] + away * away;
        truth_window += sky * away * away / (r2 * r2) * 4.0 * half[0] * half[1] / (m * m) as f64;
    }
    let truth = truth_window + room * (std::f64::consts::PI - truth_window / sky);
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let cell_sr = 4.0 * std::f64::consts::PI / 64.0;
    let mut run = |aimed: bool| {
        let probes: Vec<f64> = (0..2000).map(|_| {
            let mut sum = 0.0;
            for _ in 0..16 {
                let at = [random(), random()];
                for cell in 0..64 {
                    let d = direction(cell, at);
                    let seen = if through(d) { if aimed { 0.0 } else { sky } } else { room };
                    sum += seen * d[2].max(0.0) * cell_sr;
                }
                if aimed {
                    let q = [(2.0 * random() - 1.0) * half[0], (2.0 * random() - 1.0) * half[1]];
                    let r2 = q[0] * q[0] + q[1] * q[1] + away * away;
                    sum += sky * (away / r2.sqrt()) * 4.0 * half[0] * half[1] * (away / r2.sqrt()) / r2;
                } else {
                    // the 65th ray, anywhere: its share of the sphere's mean
                    let (z, turn) = (2.0 * random() - 1.0, random() * std::f64::consts::TAU);
                    let flat = (1.0 - z * z).sqrt();
                    let d = [flat * turn.cos(), flat * turn.sin(), z];
                    let one = (if through(d) { sky } else { room }) * d[2].max(0.0) * 4.0 * std::f64::consts::PI;
                    let grid: f64 = (0..64).map(|c| { let d = direction(c, at); (if through(d) { sky } else { room }) * d[2].max(0.0) * cell_sr }).sum();
                    sum += (one - grid) / 65.0;
                }
            }
            sum / 16.0
        }).collect();
        let mean = probes.iter().sum::<f64>() / probes.len() as f64;
        let spread = (probes.iter().map(|p| (p - mean).powi(2)).sum::<f64>() / probes.len() as f64).sqrt();
        (mean, spread / truth)
    };
    let (before, after) = (run(false), run(true));
    println!("window on a wall point: truth {truth:.1}; before mean {:.1} spread {:.1} %; after mean {:.1} spread {:.1} %",
        before.0, 100.0 * before.1, after.0, 100.0 * after.1);
    assert!((after.0 / truth - 1.0).abs() < 0.03, "{after:?} {truth}");
    assert!(after.1 < 0.5 * before.1, "{before:?} {after:?}");
}
