//! The resolve sees glass and water after the hardware blend. Check the
//! generated native and upscaled composites on the same linear radiances.
use super::super::{resolve, with_launched};

#[test]
fn lumen_haze_pane_and_water_integrate_the_volume_once_gpu() {
    let text = with_launched(true, || resolve(include_str!("../sky_resolve.wgsl").to_owned()));
    let part = |from: &str, to: &str| {
        let rest = &text[text.find(from).unwrap()..];
        &rest[..rest.find(to).unwrap()]
    };
    // Keep the production spline, stale-frame check, water depth clip,
    // sky compensation and the full-resolution and reconstruction branches.
    // A constant froxel volume isolates their weights from the light model.
    let lookup = part("fn rs_lit_fog(", "\n}\n")
        .replace("textureDimensions(rs_lit_fog_vol)", "vec3u(16, 9, 32)")
        .replace("textureSampleLevel(rs_lit_fog_vol, rs_lin, ", "sample_air(");
    let chroma = text.lines().find(|l| l.contains("= c - c_before_chroma;")).unwrap();
    let source = [r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
struct Sky { atmo: vec4f, flags: vec4u, cam_fwd: vec4f, cluster: vec4f }
var<private> skyu: Sky;
const LX_BIT_LIT_FOG = 1u;
var<private> rs_lit_fog_state: array<u32, 1>;
var<private> air: vec4f;
fn lk_lx_on(flag: u32) -> bool { return true; }
fn sample_air(pos: vec3f, level: f32) -> vec4f { return air; }
fn lk_luma(rgb: vec3f) -> f32 { return dot(rgb, vec3f(.2126, .7152, .0722)); }
// All receivers lie inside the 300 m froxel range.
fn rs_lhz_far(lit: vec3f, own: vec3f, keep: f32, vol: vec4f, raw: vec4f, dist: f32, ray: vec3f) -> vec4f {
    return vec4f(lit, keep);
}
"#, &lookup, "}", part("fn rs_lhz_sky(", "\n}\n"), "}", r#"
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) gid: vec3u) {
    let lane = gid.x % 3u;
    let sea = lane == 2u;
    let day = gid.x < 3u;
    let t = array<f32,4>(.125, 1., .75, .25)[gid.y];
    skyu = Sky(vec4f(select(-1., 1., day)), vec4u(1), vec4f(0,0,1,0), vec4f(.1,300,1,1));
    rs_lit_fog_state[0] = select(0u, 1u, gid.y > 0u);
    air = vec4f(.0625, .125, .03125, t);
    let ray = vec3f(0,0,1);
    let uv = (vec2f(gid.xy) + .5) / vec2f(6.,4.);
    let gl_in = 0.;
    let d = select(1., 0., sea);
    let sea_t = select(1e9, 40., sea);
    var dist = select(50., -1., sea);
    var rel = vec3f(0.);
"#, part("if (sea_t < 1e8 && (dist < 0.0 || sea_t < dist))", "let gl_in ="), r#"
    let vol = vec4f(.125, .25, .375, .75);
    let lhz_raw = vol;
    let surface = array<vec3f,3>(vec3f(1.,.75,.5), vec3f(.75,.125,.25), vec3f(.25,.5,.75))[lane];
    let c_before_chroma = surface * vol.a + vol.rgb;
    var c = c_before_chroma + vec3f(.0625, 0., -.03125);
"#, chroma, r#"
    let c_before_fullres = c;
    c += vec3f(.125,0.,0.);
"#, part("let lhz_air = rs_lit_fog(", "if (any(c != c))"), r#"
    let taau_on = true;
    let u_w = 1.;
    let u_acc = c_before_chroma;
"#, part("var c_cur = c;\n        if (taau_on", "// sf:TSR&MOTION_COVERAGE+"), r#"
    let k = (gid.y * 6u + gid.x) * 2u;
    results[k] = vec4f(c, dist);
    results[k+1u] = vec4f(c_cur, lhz_keep);
}
"#].join("\n");
    let Some(rows) = crate::metal_energy_tests::read_grid(source, 6, 4) else { return };
    let mut worst = 0f64;
    for (i, row) in rows.iter().enumerate() {
        let lane = i % 3;
        let base = [[1.,0.75,0.5], [0.75,0.125,0.25], [0.25,0.5,0.75]][lane];
        let surface: [f64; 3] = std::array::from_fn(|c| base[c] * 0.75 + [0.3125,0.25,0.34375][c]);
        let trans = [1., 1., 0.75, 0.25][i/6];
        let lamp = if i < 6 { [0.;3] } else { [0.0625,0.125,0.03125] };
        let y = |v: [f64; 3]| 0.2126*v[0] + 0.7152*v[1] + 0.0722*v[2];
        // A sea pixel without raster depth already contains the sky table.
        let compensation = if lane == 2 {
            (1. - trans - if i%6 < 3 { y(lamp)/y(surface) } else { 0. }).max(0.)
        } else { 0. };
        assert_eq!(row[3], if lane == 2 { 40. } else { 50. });
        assert!((f64::from(row[7]) - trans).abs() < 1e-5);
        for channel in 0..3 {
            let expected = surface[channel] * (trans + compensation) + lamp[channel];
            for stage in [0,4] {
                let error = (f64::from(row[stage+channel]) - expected).abs();
                assert!(error < 0.00002, "receiver {i}, stage {stage}, channel {channel}: {row:?}, wanted {expected}");
                worst = worst.max(error);
            }
        }
    }
    eprintln!("24 day/night, surface, pane, sea and transmission cases, native and upscaled. Maximum error {worst:.7}");
}
