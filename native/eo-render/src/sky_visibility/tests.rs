use super::*;
use wgpu::naga;

fn filled_all(s: &mut Schedule, eye: Vec3, forward: Vec3) -> usize {
    let mut frames = 0;
    loop {
        let n = s.plan(eye, forward).len();
        assert!(n <= BURST);
        frames += 1;
        if s.waiting == 0 {
            return frames;
        }
        assert!(frames < 2000);
    }
}

/// A frame casts no more than the budget, more only while coarse cells round the eye are
/// missing, and every cell of both windows is cast in the end, the coarse ones first.
#[test]
fn sky_visibility_budget_holds_and_the_coarse_grid_comes_first() {
    let mut s = Schedule::new();
    let first = s.plan(Vec3::ZERO, Vec3::X);
    assert_eq!(first.len(), BURST);
    assert!(first.iter().all(|a| a.level == 1));
    // the cells behind the eye come in the next burst, then the budget's pace
    let mut next = s.plan(Vec3::ZERO, Vec3::X);
    for _ in 0..3 {
        if next.len() == BUDGET {
            break;
        }
        next = s.plan(Vec3::ZERO, Vec3::X);
    }
    assert_eq!(next.len(), BUDGET);
    // round the eye first, then ahead of it
    assert!(first.iter().filter(|a| a.cell.x >= 0).count() > first.len() / 2, "ahead before behind");
    let frames = filled_all(&mut s, Vec3::ZERO, Vec3::X);
    assert_eq!(s.filled(), (cell_bytes() / 8) as usize);
    assert!((300..500).contains(&frames), "{frames} frames to fill both grids");
    assert!(s.plan(Vec3::ZERO, Vec3::X).is_empty(), "nothing to do once filled");
}

/// Walking keeps the cells that stay in the window; only the new slab is cast.
#[test]
fn sky_visibility_scrolling_keeps_cells() {
    let mut s = Schedule::new();
    filled_all(&mut s, Vec3::new(1.0, 1.0, 1.0), Vec3::X);
    let mut step = Vec::new();
    loop {
        step.extend(s.plan(Vec3::new(3.0, 1.0, 1.0), Vec3::X));
        if s.waiting == 0 {
            break;
        }
    }
    assert_eq!(step.len(), (LEVELS[0].dims.y * LEVELS[0].dims.z) as usize);
    assert!(step.iter().all(|a| a.level == 0));
}

/// A change casts again the cells within reach of it and no other.
#[test]
fn sky_visibility_refills_where_geometry_changed() {
    let mut s = Schedule::new();
    filled_all(&mut s, Vec3::ZERO, Vec3::X);
    let all = s.filled();
    s.changed(Vec3::new(2.0, 0.0, 2.0), Vec3::new(4.0, 3.0, 4.0));
    let lost = all - s.filled();
    assert!(lost > 100 && lost < all / 4, "{lost} of {all}");
    filled_all(&mut s, Vec3::ZERO, Vec3::X);
    assert_eq!(s.filled(), all);
}

fn validate(text: &str) {
    let module = naga::front::wgsl::parse_str(text).unwrap_or_else(|e| panic!("{}", e.emit_to_string(text)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(text)));
}

#[test]
fn sky_visibility_kernel_validates() {
    let look = crate::look::ShaderFeatures { rt_gi: true, light_field: true, radiance_cache: true, ..crate::look::ShaderFeatures::NONE };
    crate::look::with_shader_features(look, || {
        let fill = fill_source();
        assert!(fill.contains("fn sv_fill(") && !fill.contains("fn sv_sky("));
        validate(&fill);
    });
}

/// (card) The kernel's own fit over its own directions, for scenes with a known answer: open
/// sky, a ceiling over everything, a wall to the east that hides half the sky.
#[test]
#[ignore = "needs a card"]
fn sky_visibility_fit_gives_the_analytic_values_gpu() {
    let text = crate::wgsl!("../sky_visibility.wgsl");
    let common = text.split_once("// sv:fill\n").unwrap().0;
    let probe = format!(
        "{common}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    var up = 0.; var px = 0.; var nx = 0.; var pz = 0.; var nz = 0.;
    for (var i = 0u; i < 48u; i++) {{
        let y = (f32(i) + .5) / 48.;
        let r = sqrt(max(1. - y * y, 0.));
        let phi = f32(i) * 2.3999632;
        let d = vec3f(r * cos(phi), y, r * sin(phi));
        var sky = 1.;
        if (id.x == 1u) {{ sky = 0.; }}
        if (id.x == 2u && d.x > 0.) {{ sky = 0.; }}
        up += sky * d.y; px += sky * max(d.x, 0.); nx += sky * max(-d.x, 0.);
        pz += sky * max(d.z, 0.); nz += sky * max(-d.z, 0.);
    }}
    let w = 2. / 48.;
    results[id.x * 2u] = sv_fit(up * w, px * w, nx * w, pz * w, nz * w);
    results[id.x * 2u + 1u] = vec4f(0.);
}}
"
    );
    let rows = crate::metal_energy_tests::read_grid(probe, 3, 1).expect("a card");
    let want = [[0.5, 0.0, 0.5, 0.0], [0.0; 4], [0.25, -0.25, 0.25, 0.0]];
    for (row, want) in rows.iter().zip(want) {
        for k in 0..4 {
            assert!((row[k] - want[k]).abs() < 0.04, "{row:?} against {want:?}");
        }
    }
}

#[test]
fn sky_visibility_feed_validates() {
    let look = crate::look::ShaderFeatures { rt_gi: true, light_field: true, radiance_cache: true, ..crate::look::ShaderFeatures::NONE };
    crate::look::with_shader_features(look, || {
        let s = crate::light_field::sky_source();
        assert!(s.contains("fn sv_sky(") && !s.contains("rc_sample_irradiance("));
        validate(&s);
    });
}
