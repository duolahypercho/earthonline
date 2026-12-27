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

/// `body` with the gather as the launch has it, with and without the moving directions.
fn gather(body: impl Fn()) {
    for jitter in [false, true] {
        for guided in [false, true] {
            with_shader_features(room(), || rt_gi::with_lumen_screen_probes(true, || rt_gi::with_lumen_probe_visibility(true, || {
                rt_gi::with_rt_screen_trace(guided, || rt_gi::with_lumen_screen_trace(true, || rt_gi::with_lumen_surface_cache(true, || {
                    rt_gi::with_lumen_radiosity(true, || crate::radiance_cache::with_lumen_radiance_cache(true, || {
                        lumen::isolated::with_test_samples(true, || lumen::jitter::with(jitter, &body))
                    }))
                })))
            })));
        }
    }
}

fn validate(source: &str, entry: &str) {
    use wgpu::naga;
    let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{entry}: {}", e.emit_to_string(source)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module).unwrap_or_else(|e| panic!("{entry}: {}", e.emit_to_string(source)));
    assert!(module.entry_points.iter().any(|e| e.name == entry), "{entry}");
}

#[test]
fn thin_cloth_off_leaves_every_text_and_material_as_it_was() {
    gather(|| {
        let texts = || [rt_gi::lumen_source(true, false), rt_gi::lumen_source(false, false), cull("a (never read)")];
        for text in with(false, texts) {
            assert!(!text.contains("tl_"));
        }
        let look = crate::shader_src::live_wgsl!("../look_light.wgsl");
        assert!(!with(false, || crate::rt_composite::splice_look_light(look, true)).contains("m.thin_absorption <= -512.0"));
        assert!(with(true, || crate::rt_composite::splice_look_light(look, true)).contains("m.thin_absorption <= -512.0"));
        assert_eq!((with(false, card_word), with(true, card_word)), (0, 100 << 4));
    });
    let mut m: crate::authored::GpuMaterial = bytemuck::Zeroable::zeroed();
    with(false, || mark(&mut m, 0.2, 0.37));
    assert_eq!(m.thin_absorption, 0.);
}

#[test]
fn thin_cloth_marks_even_opaque_sheets_alone() {
    let marked = |flags: u32, through: f32, back: f32| {
        let mut m: crate::authored::GpuMaterial = bytemuck::Zeroable::zeroed();
        m.flags = flags;
        with(true, || mark(&mut m, through, back));
        m.thin_absorption
    };
    use crate::authored::{F_BLEND, F_GLASS, F_UV0_MAPS};
    assert!((marked(F_UV0_MAPS, 0.2, 0.37) + 512.5405).abs() < 1e-3);
    // an open weave is held, so the G-buffer's test of the range holds
    assert_eq!(marked(F_UV0_MAPS, 0.64, 0.23), -514.);
    for (flags, through, back) in [(F_BLEND, 0.2, 0.37), (F_GLASS, 0.2, 0.37), (F_UV0_MAPS, 0.0, 0.5), (F_UV0_MAPS, 0.2, 0.0), (F_UV0_MAPS, 0.7, 0.5)] {
        assert_eq!(marked(flags, through, back), 0.);
    }
    // no metal's or joinery's code
    assert!(-(TAG) < eo_assets::glb::BRUSHED_FINISH - 16.);
    // and back out of the G-buffer: a half float, 1 + ratio / 4
    let ratio = 0.2f32 / 0.37;
    let kept = ((1. + 0.25 * ratio) * 1024.).round() / 1024.; // a half float's step above 1
    assert!(((kept - 1.) * 4. - ratio).abs() < 0.004);
}

/// Every kernel that is made of the probe trace or of the gather still composes and is valid.
#[test]
fn thin_cloth_kernels_validate() {
    gather(kernels);
}

/// A running game has the lab on, and with it the shader holds every edit that a toggle may ask for.
#[test]
fn thin_cloth_kernels_validate_in_a_lab() {
    crate::lab::with_lab(|| {
        gather(|| {
            // the receiver that drops its blocked probes, on both sides of the sheet
            let gather = with(true, || rt_gi::lumen_source(false, false));
            assert!(gather.contains("var result = lp_integral(lp_used(stencil), n,") && gather.contains("let behind = lp_integral(lp_used(stencil), -n,"));
            kernels();
        });
    });
}

fn kernels() {
    use lumen::{history, speed, waves, wide};
    with(true, || {
        let trace = rt_gi::lumen_source(true, false);
        let gather = rt_gi::lumen_source(false, false);
        assert_eq!(trace.matches("select(n, -n, tl_behind) * (").count(), 1);
        assert!(gather.contains("result.irradiance += behind * tl_r;") && gather.contains("let tl_back = tl_r > 0."));
        validate(&trace, "rt_trace");
        validate(&speed::culled_trace(trace.clone()), "rt_trace");
        validate(&waves::probe_rays(&trace, true), "rt_trace");
        validate(&waves::probe_shade(&trace), "rt_wave_shade");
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
        // the stored ray keeps its half; the shade kernel weighs it by the same number
        let shade = waves::fallback_shade(&gather);
        assert!(shade.contains("irr *= select(2., 2. * tl_r, tl_back);"));
        validate(&shade, "rt_wave_shade_rays");
        if let Some(prepare) = waves::list_prepare(&gather) {
            validate(&prepare, "lo_prepare");
            validate(&waves::list_rays(&gather), "rt_wave_rays");
        }
    });
}

/// What the gather adds up, worked out: a sheet before a bright window in a dim room.
#[test]
fn thin_cloth_before_a_window_is_brighter_than_the_wall() {
    let (through, back) = (0.20f32, 0.37f32);
    // half the rays go behind, each side's count twice: the mean is the front's and the ratio of the back's
    let (front_e, behind_e) = (300f32, 8000f32);
    let mean = (0..8).map(|k| if k & 1 == 1 { behind_e * 2. * through / back } else { front_e * 2. }).sum::<f32>() / 8.;
    assert!((mean - (front_e + behind_e * through / back)).abs() < 0.01);
    let luminance = back / std::f32::consts::PI * mean;
    assert!((luminance - (300. * 0.37 + 8000. * 0.20) / std::f32::consts::PI).abs() < 0.1);
    // a wall that sends back 0.6 of the same room's light
    assert!(luminance > 5. * 300. * 0.6 / std::f32::consts::PI);
}
