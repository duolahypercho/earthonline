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
    s.changed(&[(Vec3::new(2.0, 0.0, 2.0), Vec3::new(4.0, 3.0, 4.0))]);
    let lost = all - s.filled();
    assert!(lost > 100 && lost < all / 4, "{lost} of {all}");
    filled_all(&mut s, Vec3::ZERO, Vec3::X);
    assert_eq!(s.filled(), all);
}

/// The cells of a window within reach of a box.
fn reached(level: usize, origin: IVec3, min: Vec3, max: Vec3) -> usize {
    let l = LEVELS[level];
    let lo = ((min - CHANGE_REACH[level]) / l.cell).floor().as_ivec3().max(origin);
    let hi = ((max + CHANGE_REACH[level]) / l.cell).floor().as_ivec3().min(origin + l.dims - IVec3::ONE);
    let n = (hi - lo + IVec3::ONE).max(IVec3::ZERO);
    (n.x * n.y * n.z) as usize
}

/// A frame at rest looks at no cell; a tile's box looks at its own cells and the frames
/// after at no more than are missing; far boxes look at none; a flood of boxes is joined.
#[test]
fn sky_visibility_cells_touched_are_only_those_concerned() {
    let mut s = Schedule::new();
    filled_all(&mut s, Vec3::ZERO, Vec3::X);
    let t = s.touched;
    for k in 0..10 {
        assert!(s.plan(Vec3::new(0.1 * k as f32, 0.1, 0.1), Vec3::Z).is_empty());
    }
    assert_eq!(s.touched, t, "at rest");
    let (min, max) = (Vec3::new(20.0, 0.0, 20.0), Vec3::new(30.0, 5.0, 30.0));
    let own = reached(0, s.origins()[0], min, max) + reached(1, s.origins()[1], min, max);
    s.changed(&[(min, max)]);
    assert!(own > 0 && s.touched - t <= own, "{} against {own}", s.touched - t);
    let missing = s.waiting;
    let t = s.touched;
    filled_all(&mut s, Vec3::ZERO, Vec3::X);
    // the cells behind are passed over once more in the frame that reaches them
    assert!(s.touched - t <= 2 * missing, "{} for {missing}", s.touched - t);
    let t = s.touched;
    s.changed(&[(Vec3::splat(5000.0), Vec3::splat(5001.0))]);
    assert_eq!(s.touched, t, "far away");
    let flood: Vec<_> = (0..4096).map(|k| {
        let p = Vec3::new((k % 64) as f32, 0.0, (k / 64) as f32);
        (p, p + Vec3::ONE)
    }).collect();
    s.changed(&flood);
    assert!(s.touched - t <= (cell_bytes() / 8) as usize, "{}", s.touched - t);
}

/// The order of the cells cast is that of a walk over every cell each frame (coarse before
/// fine; round the eye, ahead, behind; nearest first), through turns, steps and changes.
#[test]
fn sky_visibility_order_is_that_of_a_full_walk() {
    let mut s = Schedule::new();
    let mut held = [std::collections::HashSet::new(), std::collections::HashSet::new()];
    let orders: [Vec<IVec3>; 2] = LEVELS.map(|l| {
        let mut o: Vec<IVec3> = (0..l.dims.y)
            .flat_map(|y| (0..l.dims.z).flat_map(move |z| (0..l.dims.x).map(move |x| IVec3::new(x, y, z))))
            .collect();
        o.sort_by_key(|&o| (o - centre(&l)).length_squared());
        o
    });
    let frames = [(0.0, Vec3::X); 3].into_iter().chain([(0.0, Vec3::NEG_X); 3]).chain([(5.0, Vec3::Z); 4]).chain([(5.0, Vec3::X); 500]);
    for (frame, (x, forward)) in frames.enumerate() {
        let eye = Vec3::new(x, 1.0, 1.0);
        let boxed = (Vec3::new(-6.0, 0.0, -6.0), Vec3::new(-4.0, 2.0, -4.0));
        if frame == 8 || frame == 460 {
            s.changed(&[boxed]);
            for (level, l) in LEVELS.iter().enumerate() {
                let lo = ((boxed.0 - CHANGE_REACH[level]) / l.cell).floor().as_ivec3();
                let hi = ((boxed.1 + CHANGE_REACH[level]) / l.cell).floor().as_ivec3();
                held[level].retain(|c: &IVec3| !(c.cmpge(lo).all() && c.cmple(hi).all()));
            }
        }
        let got = s.plan(eye, forward);
        let mut burst = false;
        let mut want = Vec::new();
        for level in [1usize, 0] {
            let l = LEVELS[level];
            let origin = (eye / l.cell).floor().as_ivec3() - centre(&l);
            let window = |c: &IVec3| c.cmpge(origin).all() && c.cmplt(origin + l.dims).all();
            held[level].retain(window);
            if level == 1 {
                burst = orders[1].iter().take_while(|&&o| round_the_eye(&l, o)).any(|&o| !held[1].contains(&(origin + o)));
            }
            let tier = |o: IVec3| {
                let d = (o - centre(&l)).as_vec3();
                let flat = Vec3::new(d.x, 0.0, d.z);
                if round_the_eye(&l, o) { 0 } else if flat.dot(forward) >= -0.3 * flat.length() { 1 } else { 2 }
            };
            let mut missing: Vec<IVec3> = orders[level].iter().copied().filter(|&o| !held[level].contains(&(origin + o))).collect();
            missing.sort_by_key(|&o| tier(o));
            for o in missing {
                if want.len() < if burst { BURST } else { BUDGET } {
                    want.push(Ask { level: level as u32, cell: origin + o });
                    held[level].insert(origin + o);
                }
            }
        }
        assert_eq!(got, want, "frame {frame}");
    }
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

/// A thread casts one ray: no loop over the rays stands round the trace.
#[test]
fn sky_visibility_casts_one_ray_a_thread() {
    let text = crate::wgsl!("../sky_visibility.wgsl");
    let fill = text.split_once("// sv:fill\n").unwrap().1.split_once("// sv:read\n").unwrap().0;
    assert!(fill.contains(&format!("const SV_RAYS: u32 = {RAYS}u;")));
    assert!(fill.contains(&format!("@workgroup_size({RAYS})")));
    let body = fill.split_once("fn sv_fill(").unwrap().1;
    let (traced, summed) = body.split_once("workgroupBarrier();").unwrap();
    assert!(traced.contains("rt_hit_ex(") && !traced.contains("i < SV_RAYS"));
    assert!(summed.contains("i < SV_RAYS") && !summed.contains("rt_hit_ex("));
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
