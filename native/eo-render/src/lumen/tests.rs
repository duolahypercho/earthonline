use super::*;
use glam::DVec3;

#[test]
fn lumen_support_gpu_matches_clamped_corners_including_odd_and_max_extent() {
    let src = crate::wgsl!("support.wgsl").to_owned()
        + r#"
@group(0) @binding(0) var<storage,read_write> tests: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) gid:vec3u) {
    var matches=0u;
    let ia=gid.x / 16u;
    let ib=gid.y / 16u;
    for (var i=0u;i<16u;i++) {
        let grid = vec2u(i%4u,i/4u)+1u;
        let size = grid*16u - vec2u(3u,1u);
        let a=lp_pack(vec2u(ia%grid.x,ia/grid.x),gid.x%16u,size);
        let b=lp_pack(vec2u(ib%grid.x,ib/grid.x),gid.y%16u,size);
        if(lp_common(a,b,size)){ matches |= 1u<<i; }
    }
    let max_size=vec2u(16384u);
    let max_key=lp_pack(vec2u(1023u),15u,max_size);
    let index=2u*(gid.y*256u+gid.x);
    tests[index]=vec4f(f32(matches),max_key, f32(lp_common(max_key,max_key,max_size)),lp_pack(vec2u(0u),1u,max_size+1u));
    // Vary both active extents and all 512 encodable masks. The final
    // footprint has width/height 1, 2 or 3 along each axis.
    let size = gid.xy + 1u;
    let last = max(size / 2u, vec2u(1u)) - 1u;
    let extent = lp_footprint(last, size);
    let bits = (gid.x + gid.y*256u) % 512u;
    var accepted = 0u;
    for (var i=0u; i<9u; i++) {
        let p=last*2u+vec2u(i%3u,i/3u);
        if (lp_owns(f32(bits),p,size)) { accepted |= 1u<<i; }
    }
    let invalid = lp_owns(0.,vec2u(0u),size) ||
        lp_owns(1.5,vec2u(0u),size) || lp_owns(513.,vec2u(0u),size);
    tests[index+1u]=vec4f(vec2f(extent),f32(accepted),f32(invalid));
}
"#;
    let Some(rows) = crate::metal_energy_tests::read_grid(src, 256, 256) else {
        return;
    };
    for (i, row) in rows.iter().enumerate() {
        let (a, b) = (i % 256, i / 256);
        let mut expected = 0usize;
        for h in 1..=4 {
            for w in 1..=4 {
                let footprint = |v: usize| {
                    let base = v / 16;
                    let mut bits = 0usize;
                    if base >= w * h {
                        return bits;
                    }
                    for j in 0..4 {
                        if v & (1 << j) != 0 {
                            let x = (base % w + j % 2).min(w - 1);
                            let y = (base / w + j / 2).min(h - 1);
                            bits |= 1 << (x + y * w);
                        }
                    }
                    bits
                };
                if footprint(a) & footprint(b) != 0 {
                    expected |= 1 << ((h - 1) * 4 + w - 1);
                }
            }
        }
        assert_eq!(
            &row[..4],
            &[expected as f32, 16777215., 1., 0.],
            "keys {a} and {b}"
        );
        let tail = |v: usize| (v + 1) - 2 * (((v + 1) / 2).max(1) - 1);
        let (x, y) = (tail(a), tail(b));
        let mask = i % 512;
        let mut allowed = 0;
        for oy in 0..y {
            for ox in 0..x {
                if mask & 1 != 0 {
                    allowed |= mask & (1 << (ox + 3 * oy));
                }
            }
        }
        assert_eq!(
            &row[4..],
            &[x as f32, y as f32, allowed as f32, 0.],
            "size {}×{}, mask {mask}",
            a + 1,
            b + 1
        );
    }
}

#[test]
fn lumen_route_gpu_primary_and_mixed_shares() {
    let src = include_str!("../../tests/fixtures/probe_routes.wgsl")
        .split_once("// lp:observed-storage")
        .unwrap()
        .0
        .to_owned()
        + r#"
@group(0) @binding(0) var<storage,read_write> rows:array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) gid:vec3u) {
    let presets=array<vec3f,6>(vec3f(1.,0.,0.),vec3f(0.,1.,0.),vec3f(0.,0.,1.),
        vec3f(2.,3.,5.),vec3f(5.,5.,0.),vec3f(0.));
    let i=gid.x;
    let tags=lp_route_word(2u,32u,presets[i]);
    rows[2u*i]=vec4f(f32((tags >> 10u)&127u),f32((tags >> 17u)&127u),
        f32((tags >> 24u)&127u),f32(tags >> 31u));
    rows[2u*i+1u]=vec4f(f32(tags & 7u),f32((tags >> 3u)&127u),
        f32(tags & 65535u),0.);
}
"#;
    let Some(rows) = crate::metal_energy_tests::read_grid(src, 6, 1) else {
        return;
    };
    for (i, expected) in [
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
        [0.2, 0.3, 0.5],
        [0.5, 0.5, 0.],
    ]
    .iter()
    .enumerate()
    {
        let row = &rows[i];
        assert_eq!(&row[3..6], &[1., 2., 32.]);
        assert!((126. ..=128.).contains(&row[..3].iter().sum::<f32>()));
        for (v, e) in row[..3].iter().zip(expected) {
            assert!((v / 127. - e).abs() <= 0.5 / 127. + f32::EPSILON);
        }
    }
    assert_eq!(rows[5][3], 0.);
    assert_eq!(rows[5][6], (2u32 | (32u32 << 8)) as f32);
}

const NORMALS: [[f64; 3]; 11] = [
    [1., 0., 0.],
    [0., 1., 0.],
    [0., 0., 1.],
    [0.0001, 0., 1.],
    [-0.0001, 0., 1.],
    [0.0001, 1., 0.],
    [-0.0001, 1., 0.],
    [0., 0., -1.],
    [0.31, -0.47, 0.826],
    [-0.78, 0.43, 0.21],
    [1. / 1023., 1. / 1023., 1.],
];

// Double-precision oracle for integrating the fixed set of texel-center
// directions. Distinguish error against this quadrature from its own
// discretization error relative to the continuous Lambertian integral.
fn quadrature(n: DVec3, sample: impl Fn(usize, usize, DVec3) -> DVec3) -> (DVec3, usize) {
    let mut sum = DVec3::ZERO;
    let mut count = 0;
    for y in 0..8 {
        for x in 0..8 {
            let a = (2 * x + 1) as f64 / 8. - 1.;
            let b = (2 * y + 1) as f64 / 8. - 1.;
            let z = 1. - a.abs() - b.abs();
            let radius = 1. - z.abs();
            let angle = std::f64::consts::FRAC_PI_4 * (1. + (b.abs() - a.abs()) / radius);
            let pole = (1. - radius.powi(2)).copysign(z);
            let ring = (1. - pole.powi(2)).sqrt();
            let d = DVec3::new(
                ring * angle.cos().copysign(a),
                ring * angle.sin().copysign(b),
                pole,
            );
            let cosine = d.dot(n);
            if cosine <= 0. {
                continue;
            }
            count += 1;
            sum += sample(x, y, d) * cosine;
        }
    }
    (sum * (2. * std::f64::consts::PI / count as f64), count)
}

#[cfg(target_os = "macos")]
fn oracle(n: DVec3, pattern: usize) -> (DVec3, usize) {
    quadrature(n, |_, _, d| match pattern {
        0 | 5 => DVec3::ONE,
        1 => DVec3::ONE + 0.5 * d,
        2 if d.x > 0. => DVec3::ONE,
        4 => DVec3::X,
        8 => DVec3::new(2., 0., 1.) / 3.,
        9 => DVec3::Z,
        _ => DVec3::ZERO,
    })
}

#[test]
fn lumen_screen_probe_scope_and_fixed_center_oracle() {
    with_lumen_screen_probes(false, || {
        assert!(!lumen_screen_probes_enabled());
        with_lumen_screen_probes(true, || assert!(lumen_screen_probes_enabled()));
        assert!(!lumen_screen_probes_enabled());
    });
    for coordinates in NORMALS {
        let n = DVec3::from_array(coordinates).normalize();
        let (white, count) = oracle(n, 0);
        let linear = oracle(n, 1).0;
        let pi = std::f64::consts::PI;
        let exact = pi * DVec3::ONE + (pi / 3.) * n;
        let error = (linear - exact).abs().max_element() / pi;
        if n.z.abs() == 1. {
            assert_eq!(count, 24);
            assert!((white.x / pi - 1.25).abs() < 1e-6);
        } else {
            assert_eq!(count, 32);
            assert!(error < 0.1, "{n:?} {error}");
        }
        eprintln!(
            "Lumen n={n:?} bins={count} constant E/pi={:.7} linear max error/pi={error:.7}",
            white.x / pi
        );
        assert_eq!(oracle(n, 3), (DVec3::ZERO, count));
    }
}

// Exercise the actual gather and interpolation math. Only substitute the
// radiance load, using a field with a known continuous integral. The live
// TLAS test separately exercises the real atlas, dispatch and bindings.
fn angular_check_shader() -> String {
    let common = crate::wgsl!("probe_trace.wgsl")
        .split_once("// lp:trace-only")
        .unwrap()
        .0;
    let body = crate::wgsl!("integrate.wgsl");
    let weights = body.split_once("fn lp_select(").unwrap().0;
    let integral = between(body, "struct LpIntegral", "fn lp_receiver(")
        .replace("textureLoad(rt_in_a, vec2i(p), 0)", "test_field(p)");
    let mut source = String::from("const LK_PI = 3.141592653589793;\n");
    source.push_str(common);
    source.push_str(weights);
    source.push_str("struct LpIntegral");
    source.push_str(&integral);
    source.push_str(r#"
struct Result { a: vec4f, b: vec4f }
@group(0) @binding(0) var<storage,read_write> output: array<Result>;
var<private> pattern: u32;
fn test_field(p: vec2u) -> vec4f {
    let d = lp_direction(p % 8u);
    switch pattern {
        case 1u: { return vec4f(1. + .5 * d, 1.); }
        case 2u: { return vec4f(select(0., 1., d.x > 0.)); }
        case 3u: { return vec4f(0.); }
        case 4u, 8u, 9u: { return select(vec4f(0.,0.,1.,0.), vec4f(1.,0.,0.,0.), p.x < 8u); }
        default: { return vec4f(1.); }
    }
}
@compute @workgroup_size(8,8)
fn furnace(@builtin(global_invocation_id) gid: vec3u, @builtin(workgroup_id) id: vec3u) {
    lp_prepare(gid.xy);
    if (any(gid.xy % 8u != vec2u(0u))) { return; }
    let normals = array<vec3f, 11>(
        vec3f(1,0,0), vec3f(0,1,0), vec3f(0,0,1), vec3f(.0001,0.,1.), vec3f(-.0001,0.,1.),
        vec3f(.0001,1.,0.), vec3f(-.0001,1.,0.), vec3f(0,0,-1), vec3f(.31,-.47,.826), vec3f(-.78,.43,.21),
        vec3f(1./1023., 1./1023., 1.));
    let n = normalize(normals[id.x]);
    pattern = id.y;
    let stencil = lp_stencil(vec2u(8), vec2u(32), 0u);
    var distance = vec4f(0.);
    if (pattern == 4u) { distance = vec4f(0.,1.,0.,1.); }
    if (pattern == 5u) { distance = vec4f(.04); }
    if (pattern == 6u) { distance = vec4f(.95); }
    // Contrasting fields test what this interpolation can distinguish.
    // At 1% relative displacement a neighbor retains half its weight.
    // At 4% the relaxed path can still rely entirely on a distant neighbor.
    var valid = vec4f(select(1., 0., pattern == 7u));
    if (pattern == 8u) { distance = vec4f(0., .01, 0., .01); }
    if (pattern == 9u) { distance = vec4f(.04); valid = vec4f(0.,1.,0.,1.); }
    let resolved = lp_resolve(stencil, 1., distance, valid);
    var value = LpIntegral();
    if (resolved.reason <= 2u) { value = lp_integral(resolved, n, n, .7); }
    let sizes = array<vec2u, 11>(vec2u(1), vec2u(2), vec2u(3), vec2u(5), vec2u(15,16),
        vec2u(16,17), vec2u(17,33), vec2u(1281,719), vec2u(1920,1080), vec2u(803,513), vec2u(1279,721));
    let size = sizes[id.x];
    let edge = lp_stencil(size - 1u, size, id.y);
    var bounds_ok = true;
    for (var i = 0u; i < 4u; i++) {
        bounds_ok = bounds_ok && all(edge.tile[i] < lp_grid(size))
            && all(vec2u(lp_pixel(edge.tile[i], size, id.y)) < size) && edge.weights[i] >= 0.;
    }
    output[id.y * 11u + id.x] = Result(vec4f(value.irradiance, f32(value.directions)),
        vec4f(f32(resolved.reason), dot(edge.weights, vec4f(1.)), select(0.,1.,bounds_ok), value.open));
}
"#);
    crate::look::with_shader_features(crate::look::ShaderFeatures::NONE, || {
        crate::look::sf_select(&source)
    })
}

#[test]
fn lumen_screen_probe_angular_fixture_validates() {
    let src = angular_check_shader();
    let module = wgpu::naga::front::wgsl::parse_str(&src)
        .unwrap_or_else(|err| panic!("{}", err.emit_to_string(&src)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|err| panic!("{}", err.emit_to_string(&src)));
}

#[test]
fn lumen_gather_gpu_constant_linear_black_occlusion_and_planes() {
    let src = angular_check_shader();
    let Some(rows) = crate::metal_energy_tests::read_grid(src, NORMALS.len() as u32, 10) else {
        return;
    };
    for (i, row) in rows.iter().enumerate() {
        let pattern = i / NORMALS.len();
        let n = DVec3::from_array(NORMALS[i % NORMALS.len()]).normalize();
        let (expected, count) = oracle(n, pattern);
        let got = DVec3::new(row[0] as f64, row[1] as f64, row[2] as f64);
        assert!(
            (got - expected).abs().max_element() < 3e-5,
            "{i} {row:?} {expected:?}"
        );
        assert_eq!(
            row[3] as usize,
            if matches!(pattern, 6 | 7) { 0 } else { count }
        );
        assert_eq!(row[4] as u32, [1, 1, 1, 1, 1, 2, 3, 4, 1, 2][pattern]);
        assert!(
            (row[5] - 1.).abs() < 1e-6 && row[6] == 1.,
            "edge {i} {row:?}"
        );
        if pattern == 3 {
            assert_eq!(row[7], 0.);
        }
        if i % NORMALS.len() == 1 {
            eprintln!(
                "Lumen angular pattern {pattern}: E/pi={:?}, {} directions, support={}",
                got / std::f64::consts::PI,
                row[3],
                row[4]
            );
        }
    }
}
