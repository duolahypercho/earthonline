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
    assert_eq!(s.filled(), (cell_bytes() / 40) as usize);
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
    assert!(s.touched - t <= (cell_bytes() / 40) as usize, "{}", s.touched - t);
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
        crate::one_light_cache::with_launched(|| {
            let fill = fill_source();
            assert!(fill.contains("fn sv_fill(") && fill.contains("fn br_hit(") && !fill.contains("fn sv_room("));
            validate(&fill);
        });
    });
}

/// A thread casts one ray: no loop over the rays stands round the trace. Each hit's light
/// comes from its cell, the sun or the sky, and the feed takes the grids' irradiance into the
/// same sum as the probes'.
#[test]
fn sky_visibility_casts_one_ray_a_thread_and_takes_the_cells_light() {
    let text = crate::wgsl!("../sky_visibility.wgsl");
    let fill = text.split_once("// sv:fill\n").unwrap().1.split_once("// sv:read\n").unwrap().0;
    assert!(fill.contains(&format!("const SV_RAYS: u32 = {RAYS}u;")));
    assert!(fill.contains(&format!("@workgroup_size({RAYS})")));
    assert!(fill.contains("br_hit(q, d, h.t)") && fill.contains("lh_cells[slot].light") && fill.contains("rt_sky_radiance("));
    let body = fill.split_once("fn sv_fill(").unwrap().1;
    let (traced, summed) = body.split_once("workgroupBarrier();").unwrap();
    assert!(traced.contains("sv_light(") && !traced.contains("i < SV_RAYS"));
    assert!(summed.contains("i < SV_RAYS") && !summed.contains("sv_light("));
    let feed = crate::wgsl!("../light_field.wgsl");
    let sky = include_str!("../light_field.rs");
    for line in [
        "let vis = select(1.0, clamp(lk_luma(e.rgb) / max(lo, 1e-6), 0.0, 1.0), lo > 1e-6);",
        "let bounce = max(e.rgb - eo * vis, vec3<f32>(0.0)) * (src.a / LK_PI);",
    ] {
        assert!(feed.contains(line) && sky.contains(line), "{line}");
    }
}

/// Filled cells are cast again a few a frame, each once a turn.
#[test]
fn sky_visibility_refresh_goes_round_the_filled_cells() {
    let mut s = Schedule::new();
    filled_all(&mut s, Vec3::ZERO, Vec3::X);
    let all = s.filled();
    let mut seen = std::collections::HashSet::new();
    for _ in 0..all.div_ceil(REFRESH) {
        let mut out = Vec::new();
        s.refresh(REFRESH, &mut out);
        assert!(out.len() <= REFRESH);
        seen.extend(out.iter().map(|a| (a.level, a.cell.to_array())));
    }
    assert_eq!(seen.len(), all);
}

// ---- a sealed room with one lamp, on the processor ----
//
// The kernels' arithmetic mirrored: the directions and sums of `sv_fill`, the six-axis
// evaluation of `sv_level`, the sum of `lf_feed` and the diffuse and specular occlusion that
// read the target's `a` (look_light.wgsl: diffuse `a`, specular `pow(nv + a, k) - 1 + a`).

const HALF: Vec3 = Vec3::new(2.5, 1.5, 2.0);
// 0.6 m under the ceiling. A lamp closer to a face makes a small bright patch there that
// `RAYS` directions meet unevenly (at 0.3 m up to a third off).
const LAMP: Vec3 = Vec3::new(0.4, 0.9, 0.3);
const ALBEDO: f32 = 0.6;

/// Where a ray from inside the room meets it, and the face's inward normal.
fn wall(p: Vec3, d: Vec3) -> (Vec3, Vec3) {
    let mut t = f32::MAX;
    let mut n = Vec3::ZERO;
    for k in 0..3 {
        if d[k].abs() > 1e-6 {
            let at = (HALF[k].copysign(d[k]) - p[k]) / d[k];
            if at < t {
                t = at;
                n = Vec3::ZERO;
                n[k] = -d[k].signum();
            }
        }
    }
    (p + d * t, n)
}

/// What a wall's cell holds: the lamp's light off it (radiance), no sky anywhere.
fn cell_light(q: Vec3, n: Vec3) -> f32 {
    let v = LAMP - q;
    ALBEDO / std::f32::consts::PI * 40.0 * n.dot(v.normalize()).max(0.0) / v.length_squared()
}

/// The irradiance at `p` for `n` by many rays: what a converged probe holds there.
fn exact(p: Vec3, n: Vec3) -> f32 {
    let (mut sum, mut held) = (0.0, 0.0);
    for i in 0..40_000u32 {
        let d = dir(i, 40_000);
        let w = n.dot(d).max(0.0);
        if w > 0.0 {
            let (q, m) = wall(p, d);
            sum += cell_light(q, m) * w;
            held += w;
        }
    }
    sum / held * std::f32::consts::PI
}

fn dir(i: u32, of: u32) -> Vec3 {
    let y = 1.0 - (2.0 * i as f32 + 1.0) / of as f32;
    let r = (1.0 - y * y).max(0.0).sqrt();
    let phi = i as f32 * 2.3999632;
    Vec3::new(r * phi.cos(), y, r * phi.sin())
}

fn grid(p: Vec3, n: Vec3) -> f32 {
    let mut e = [0.0; 6];
    for (a, e) in e.iter_mut().enumerate() {
        let (mut sum, mut held) = (0.0, 0.0);
        for i in 0..RAYS {
            let d = dir(i, RAYS);
            let w = if a % 2 == 1 { -d[a / 2] } else { d[a / 2] }.max(0.0);
            let (q, m) = wall(p, d);
            sum += cell_light(q, m) * w;
            held += w;
        }
        *e = sum * std::f32::consts::PI / held;
    }
    (0..3).map(|k| n[k] * n[k] * e[2 * k + usize::from(n[k] < 0.0)]).sum()
}

/// (diffuse, specular occlusion) a surface gets through the feed from irradiance `e`.
fn read(e: f32, open: f32, screen: f32) -> (f32, f32) {
    let vis = (e / open).clamp(0.0, 1.0);
    let a = screen * vis;
    let diffuse = open * a + (e - open * vis).max(0.0) * screen;
    let (nv, rough) = (0.8f32, 0.3f32);
    (diffuse, ((nv + a).powf((-16.0 * rough - 1.0).exp2()) - 1.0 + a).clamp(0.0, 1.0))
}

/// A metal front (no diffuse of its own: it lives by the specular's occlusion) and a white
/// surface in a sealed room with one lamp read the same from the grids as from converged
/// probes. From the sky's share alone, which is nothing indoors, both read black.
#[test]
fn sky_visibility_sealed_room_keeps_the_lamps_light() {
    let (screen, open) = (0.9, 2.0 * std::f32::consts::PI);
    for (name, p, n) in [
        ("metal front", Vec3::new(-0.8, -0.4, 0.2), Vec3::X),
        ("white top", Vec3::new(0.5, -0.6, -0.4), Vec3::Y),
        ("white wall", Vec3::new(2.4, 0.0, 0.0), Vec3::NEG_X),
    ] {
        let probes = read(exact(p, n), open, screen);
        let grids = read(grid(p, n), open, screen);
        assert!(probes.0 > 0.05 && probes.1 > 0.02, "{name}: {probes:?}");
        for (g, w) in [(grids.0, probes.0), (grids.1, probes.1)] {
            assert!((g / w - 1.0).abs() < 0.04, "{name}: {grids:?} against {probes:?}");
        }
        assert_eq!(read(0.0, open, screen).0, 0.0);
    }
}

/// A courtyard open to the sky, its walls in shade and out of the gather's sight (no cells):
/// what a point on its floor gets. With such hits black, only the sky straight above arrives;
/// with the sky that one more ray from each hit meets (the shader's rule) it comes much nearer
/// to the light that has bounced. Sealed, such a ray leaves by nothing and adds nothing.
#[test]
fn sky_visibility_a_hit_without_a_cell_gets_the_sky_it_sees() {
    const YARD: Vec3 = Vec3::new(5.0, 6.0, 5.0);
    const ALB: f32 = 0.35;
    let pi = std::f32::consts::PI;
    // (point, normal) where a ray meets a wall or the floor; None: out of the open top
    let meet = |p: Vec3, d: Vec3| {
        let (mut t, mut n) = (f32::MAX, Vec3::ZERO);
        for k in 0..3 {
            if d[k].abs() > 1e-6 {
                let at = (YARD[k].copysign(d[k]) - p[k]) / d[k];
                if at < t {
                    t = at;
                    n = Vec3::ZERO;
                    n[k] = -d[k].signum();
                }
            }
        }
        (n.y >= 0.0).then(|| (p + d * t + n * 1e-3, n))
    };
    // irradiance at p for n, a sky of radiance 1, hits given by `hit`
    let irradiance = |p: Vec3, n: Vec3, rays: u32, hit: &dyn Fn(Vec3, Vec3) -> f32| {
        let (mut sum, mut held) = (0.0, 0.0);
        for i in 0..rays {
            let d = dir(i, rays);
            let w = n.dot(d).max(0.0);
            if w > 0.0 {
                sum += w * meet(p, d).map_or(1.0, |(q, m)| hit(q, m));
                held += w;
            }
        }
        sum / held * pi
    };
    let black = |_: Vec3, _: Vec3| 0.0;
    // the shader's rule (`sv_sun`): one cosine-weighted ray from the hit, its direction by
    // the thread; the sky if it leaves by the open top
    let lane = std::cell::Cell::new(0u32);
    let rule = |q: Vec3, n: Vec3| {
        let k = lane.replace((lane.get() + 1) % RAYS) as f32;
        let u = (k * 0.754_877_7 + 0.5).fract();
        let phi = std::f32::consts::TAU * (k * 0.569_840_3 + 0.5).fract();
        let side = n.cross(if n.x.abs() > 0.9 { Vec3::Y } else { Vec3::X }).normalize();
        let up = n * (1.0 - u).sqrt() + (side * phi.cos() + n.cross(side) * phi.sin()) * u.sqrt();
        if up.y > 0.0 && meet(q, up).is_none() { ALB } else { 0.0 }
    };
    // three bounces, traced
    let once = |q: Vec3, n: Vec3| ALB / pi * irradiance(q, n, 96, &black);
    let twice = |q: Vec3, n: Vec3| ALB / pi * irradiance(q, n, 96, &once);
    let (p, n) = (Vec3::new(1.0, -5.0, 0.5), Vec3::X);
    let truth = irradiance(p, n, 600, &twice);
    let (dark, lit) = (irradiance(p, n, 600, &black), irradiance(p, n, 600, &rule));
    assert!(dark < 0.85 * truth, "{dark} of {truth}");
    // one more bounce of the sky: much nearer, and never more light than truly arrives
    assert!(lit > dark + 0.5 * (truth - dark) && lit < 1.05 * truth, "black {dark}, rule {lit}, true {truth}");
    let text = crate::wgsl!("../sky_visibility.wgsl");
    assert!(text.contains("sky = rt_sky_radiance(up) * rt_sun_visible(p + h.n * .01, up, SV_REACH);"));
    assert!(text.contains("* (e / LK_PI + sky) + rt_emitted(h);"));
}

// Run the real traversal and wall writer with scripted intersections. Distinct
// colours tell a cached answer, a sun-lit hit and an open ray apart.
#[test]
fn sky_visibility_skips_excluded_hits_at_ray_limits_gpu() {
    let shader = crate::wgsl!("../sky_visibility.wgsl");
    let fill = with_walls(shader.split_once("// sv:fill\n").unwrap().1.split_once("// sv:read\n").unwrap().0);
    let function = |name: &str| {
        let text = &fill[fill.find(name).unwrap()..];
        &text[..text.find("\n}").unwrap() + 2]
    };
    let limits = &fill[fill.find("const SV_REACH:").unwrap()..fill.find("var<workgroup> sv_ray:").unwrap()];
    let src = [limits, r#"
struct RtHit { hit: bool, t: f32, flags: u32, n: vec3f }
const RT_F_GLASS = 1u;
const RT_HF_PERSON = 2u;
const RT_HF_CAR_PAINT = 4u;
const RT_HF_WATER = 8u;
const RT_HF_BACKFACE = 16u;
const LH_NONE = 0xffffffffu;
struct Cell { light: vec3f }
var<private> lh_cells: array<Cell, 1>;
var<private> sv_hit_plane: vec4f;
var<private> scenario: u32;
var<private> cached: bool;
var<private> calls: u32;
var<private> invalid: bool;
fn rt_hit_ex(o: vec3f, d: vec3f, start: f32, end: f32, back: bool, cutoff: f32) -> RtHit {
    invalid = invalid || !(start < end);
    calls++;
    var h = RtHit(true, f32(calls), RT_F_GLASS, d);
    if (scenario < 5u) {
        if (calls == SV_STEPS) {
            h.flags = array<u32, 5>(0u, RT_F_GLASS, RT_HF_PERSON, RT_HF_CAR_PAINT, RT_HF_WATER)[scenario];
        }
    } else if (calls == 1u) {
        h.t = end - array<f32, 3>(.01, .05, .1)[scenario - 5u];
    } else {
        h.t = end - .01;
        h.flags = 0u;
    }
    return h;
}
fn br_hit(q: vec3f, d: vec3f, t: f32) -> u32 { return select(LH_NONE, 0u, cached); }
fn sv_sun(h: RtHit, p: vec3f, lane: u32) -> vec3f { return vec3f(0., 1., 0.); }
fn rt_sky_radiance(d: vec3f) -> vec3f { return vec3f(0., 0., 1.); }
"#, function("fn sv_note("), function("fn sv_light("), r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    scenario = id.x;
    cached = id.y == 0u;
    lh_cells[0].light = vec3f(1., 0., 0.);
    let i = 2u * (8u * id.y + id.x);
    results[i] = sv_light(vec3f(0.), vec3f(0., 0., 1.), 0u);
    results[i + 1u] = vec4f(sv_hit_plane.w, f32(calls), select(0., 1., invalid), f32(SV_STEPS));
}
"#].join("\n");
    let Some(rows) = crate::metal_energy_tests::read_grid(src, 8, 2) else { return };
    for (i, row) in rows.iter().enumerate() {
        let case = i % 8;
        let opaque = case == 0 || case == 7;
        let rgb = if !opaque { [0., 0., 1.] } else if i < 8 { [1., 0., 0.] } else { [0., 1., 0.] };
        assert_eq!(&row[..3], &rgb, "lighting case {i}");
        assert_eq!(row[3], 0., "inside case {i}");
        let plane = match case { 0 => row[7], 7 => 59.99, _ => -1. };
        assert!((row[4] - plane).abs() < 1e-5, "wall case {i}: {row:?}");
        assert_eq!(row[5], match case { 0..=4 => row[7], 7 => 2., _ => 1. }, "queries case {i}");
        assert_eq!(row[6], 0., "invalid interval case {i}");
    }
}

#[test]
fn sky_visibility_feed_validates() {
    let look = crate::look::ShaderFeatures { rt_gi: true, light_field: true, radiance_cache: true, ..crate::look::ShaderFeatures::NONE };
    crate::look::with_shader_features(look, || {
        let s = crate::light_field::sky_source();
        assert!(s.contains("fn sv_room(") && !s.contains("rc_sample_irradiance("));
        validate(&s);
    });
}
