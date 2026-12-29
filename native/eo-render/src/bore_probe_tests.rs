// Exercise the two specializations of the bore shader against the same
// receiver. Only the incident clustered lamp and frame uniforms are fixtures.
fn bore_probe_shader() -> String {
    fn body<'a>(shader: &'a str, name: &str) -> &'a str {
        let start = shader.find(&format!("fn {name}(")).unwrap_or_else(|| panic!("missing {name}"));
        let code = &shader[start..];
        &code[..code.find("\n}").unwrap() + 2]
    }
    let structures = crate::structures::wgsl();
    let specialize = |bore_probe| {
        let f = ShaderFeatures {
            structures: true,
            tunnels: true,
            bore_probe,
            ..ShaderFeatures::NONE
        };
        with_shader_features(f, || sf_select(&structures))
    };
    let lit = specialize(true);
    let plain = specialize(false);
    let baseline = body(&plain, "sx_bore_light_at");
    assert!(!baseline.contains("look.ao_params"), "probe survived specialization");
    let common = crate::wgsl!("look_common.wgsl");
    let sky = crate::wgsl!("sky_common.wgsl");
    let light = crate::wgsl!("look_light.wgsl");
    let mut src = format!("const LM_F_LANDMARK: u32 = {}u;\n", crate::landmarks::F_LANDMARK);
    src += r#"
const LM_FOG_CAP_M: f32 = 1000.; // unused on the non-landmark receiver
const SF_PHYS_SKY: bool = true;
struct Material { flags: u32 }
struct Surface { n: vec3f, rough: f32, albedo: vec3f, metal: f32, ao: f32, alpha: f32 }
struct Rig {
    cam_pos: vec4f, cam_fwd: vec4f, fog: vec4f, ao_params: vec4f,
    hemi_sky: vec4f, hemi_ground: vec4f, ambient: vec4f, sh: array<vec4f, 9>,
    sources: vec4f,
}
struct Air { flags: vec4u, lights: vec4u, twi: vec4f, night: vec4f }
struct View { copy_step: vec4f, cam_pos: vec4f }
var<private> look: Rig;
var<private> frame: View;
var<private> skyu: Air;
var<private> sx_glint: vec3f;
var<private> incident: vec3f;
fn sky_local_lights(p: vec3f, n: vec3f, v: vec3f, a: vec3f, f0: vec3f, rough: f32) -> vec3f {
    return incident;
}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
"#;
    for (shader, name) in [
        (common, "LK_PI"),
        (sky, "SKY_LIGHTS"),
        (&lit, "SX_TH_OVER"),
        (&lit, "SX_TH_ZONE_M"),
        (&lit, "SX_TH_SPEED"),
        (&lit, "SX_PORTAL_SKY"),
        (&lit, "SX_PORTAL_R2"),
        (&lit, "SX_PORTAL_DAY_M"),
        (&lit, "SX_PHYSICAL_PORTAL_SKY"),
        (&lit, "SX_BORE_DAYLIGHT"),
        (&lit, "SX_BORE_BOUNCE"),
        (&lit, "SX_LUMINAIRE_OVER"),
        (&lit, "SX_LUMINAIRE_BIT"),
        (&lit, "SX_LAMP_RGB"),
    ] {
        let start = shader.find(&format!("const {name}:")).unwrap_or_else(|| panic!("missing {name}"));
        let code = &shader[start..];
        src += &code[..code.find(';').unwrap() + 1];
        src += "\n";
    }
    for (shader, name) in [
        (common, "lk_smooth"),
        (common, "lk_luma"),
        (sky, "sky_on"),
        (light, "lk_dfg"),
        (light, "lk_phys"),
        (light, "lk_sh"),
        (crate::wgsl!("landmarks_surface.wgsl"), "lm_fog_depth"),
        (&lit, "sx_threshold"),
        (&lit, "sx_portal_fill"),
        (&lit, "sx_portal_sky_at"),
        (&lit, "sx_bore_light_at"),
    ] {
        src += body(shader, name);
        src += "\n";
    }
    src += &baseline.replacen("fn sx_bore_light_at(", "fn bore_normal(", 1);
    src += r#"
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) grid: vec3u) {
    // Every combination of a clustered lamp, powered lining, visible sky,
    // diffuser and reflected strip. Vary view distance separately from depth.
    let mask = id.x;
    let zone = id.y % 9u;
    let world = vec3f(0., 0., 10. + 10. * f32(id.y / 9u));
    look.cam_fwd.z = 1.;
    look.fog = vec4f(10., 30., 0., 0.);
    let n = vec3f(0., 1., 0.);
    let s = Surface(n, 1., vec3f(1.), 0., 0.8, 0.75);
    let m = Material(0u);
    var d = 0.;
    skyu.flags.x = SKY_LIGHTS;
    skyu.lights.x = 1u;
    switch zone {
        case 1u: { d = -1.; }
        case 2u: { d = sqrt(SX_PORTAL_R2); }
        case 3u: { d = SX_PORTAL_DAY_M; }
        case 4u: { d = SX_TH_ZONE_M; }
        case 5u: { skyu.night.x = 1.; }
        // Stale twi.w must not power the lining, glint or fog.
        case 6u: { skyu.lights.x = 0u; }
        case 7u: { skyu.flags.x = 0u; }
        case 8u: { frame.copy_step.z = 1.; }
        default: {}
    }
    if ((mask & 1u) != 0u && zone < 6u) { incident = vec3f(0.36, 0.12, 0.06); }
    if ((mask & 2u) != 0u) { skyu.twi.w = 0.02; }
    if ((mask & 4u) != 0u) { look.hemi_sky = vec4f(0.6, 0.7, 1., 0.); }
    let kind = select(0u, SX_LUMINAIRE_BIT, (mask & 8u) != 0u);
    if ((mask & 16u) != 0u) { sx_glint = vec3f(0.03, 0.02, 0.01); }

    let ordinary = sx_bore_light_at(s, m, n, world, kind, d);
    look.ao_params.z = 22.;
    let direct = sx_bore_light_at(s, m, n, world, kind, d);
    look.ao_params.z = 24.;
    let channels = sx_bore_light_at(s, m, n, world, kind, d);
    let normal = bore_normal(s, m, n, world, kind, d);
    look.ao_params.z = 25.;
    let split = sx_bore_light_at(s, m, n, world, kind, d);
    let i = 2u * (id.y * grid.x + id.x);
    results[i] = vec4f(lk_luma(normal.rgb), channels.gb, direct.g);
    results[i + 1u] = vec4f(direct.b, split.rgb);
    if (any(abs(ordinary - normal) > vec4f(1e-5)) || direct.r != 0. || channels.r != 0.
        || any(vec4f(normal.a, direct.a, channels.a, split.a) != vec4f(s.alpha))) {
        results[i] = vec4f(-1.);
    }
}
"#;
    src
}

#[test]
fn bore_probe_shader_permutations_validate() {
    let src = bore_probe_shader();
    let module = wgpu::naga::front::wgsl::parse_str(&src)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
}

#[test]
fn bore_probe_gpu_lamps_portal_and_fog_close_against_normal() {
    use crate::structures as sx;
    let Some(rows) = read_grid(bore_probe_shader(), 32, 9 * 3) else { return };
    let y = |[r, g, b]: [f32; 3]| 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let lamp = y(sx::TUNNEL_LAMP_LINEAR);
    let pi = std::f32::consts::PI;
    let mut max_error = 0_f32;
    for (i, row) in rows.iter().enumerate() {
        let mask = i % 32;
        let zone = i / 32 % 9;
        let fog = (i / (32 * 9)) as f32 * 0.5;
        let d = match zone {
            1 => -1.,
            2 => sx::PORTAL_R_M,
            3 => sx::PORTAL_DAY_M,
            4 => sx::THRESHOLD_ZONE_M,
            _ => 0.,
        };
        let th = if d < 0. || zone == 5 {
            1.
        } else {
            (sx::threshold_over_interior() * sx::threshold_share(d)).max(1.) as f32
        };
        let aperture = if mask & 4 == 0 || d < 0. || d >= sx::PORTAL_DAY_M {
            0.
        } else {
            (sx::PORTAL_MOUTH_SKY / (1. + (d / sx::PORTAL_R_M).powi(2))) as f32
        };
        let clustered = if mask & 1 != 0 && zone < 6 { y([0.36, 0.12, 0.06]) } else { 0. };
        let e = if mask & 2 != 0 && zone < 6 { 0.02 } else { 0. };
        // White dielectric, unit roughness, normal incidence. The two
        // hemispherical lamp terms sum to 1/pi. Sky is diffuse only.
        let fss = 0.04 * (0.468 - 1.04 * 0.015) + 1.04 * 0.015 - 0.018;
        let portal = (1. - fog) * aperture * y([0.6, 0.7, 1.]) * (1. - fss) * 0.8 / pi;
        let threshold = e * (th - 1.) * 0.8 / pi;
        let strip = e * th * sx::LUMINAIRE_OVER_INTERIOR as f32;
        let diffuser = if mask & 8 != 0 { strip * lamp } else { 0. };
        let glint = if mask & 16 != 0 { strip * y([0.03, 0.02, 0.01]) } else { 0. };
        let bounce = sx::BORE_BOUNCE as f32;
        let indirect = e * th * bounce * 0.8 / pi + glint;
        let direct = clustered + threshold;
        let air = e * th * (1. + bounce) * 0.5 / pi * lamp;
        let bore = (1. - fog) * (direct + indirect + diffuser) + fog * air;
        let expected = [bore + portal, bore, portal, direct, diffuser, clustered, threshold, indirect];
        let residual = (row[0] - row[1] - row[2]).abs();
        max_error = max_error.max(residual);
        assert!(residual < 3e-6, "partition mask={mask} zone={zone} fog={fog} {row:?}");
        for (got, want) in row.iter().zip(expected) {
            assert!((got - want).abs() < 3e-6 * want.max(1.),
                "mask={mask} zone={zone} fog={fog} got={row:?} expected={expected:?}");
        }
        if e == 0. && clustered == 0. && aperture == 0. {
            assert_eq!(*row, [0.; 8], "unpowered mask={mask} zone={zone} fog={fog}");
        }
    }
    eprintln!("bore probe: {} linear samples, maximum mode 24 closure error {max_error}", rows.len());
}
