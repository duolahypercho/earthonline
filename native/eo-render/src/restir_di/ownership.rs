//! Exercise the clustered lamp gate against the ray proposal predicate. Keep
//! visibility independent: a blocked ray must never restore the raster term.
use crate::look::{ShaderFeatures, with_shader_features};

fn function<'a>(src: &'a str, name: &str) -> &'a str {
    let begin = src.find(&format!("fn {name}(")).unwrap();
    &src[begin..begin + src[begin..].find("\n}").unwrap() + 2]
}

#[test]
fn direct_diffuse_has_one_owner_gpu() {
    for pt in [false, true] {
        let flags = ShaderFeatures {
            restir_di: true,
            pt_restir_di: pt,
            garage_lights: true,
            supermarket: true,
            ..ShaderFeatures::NONE
        };
        let (city, trace) = with_shader_features(flags, || {
            (crate::look::city_shader_source(), super::shader_source())
        });
        let common = function(&city, "lk_di_support");
        let proposal = function(&trace, "rdi_light_eligible");
        let init = function(&city, "rtg_init");
        let receiver = &city[city.find("var rdi_skip =").unwrap()..];
        let receiver = &receiver[..receiver.find("// CAR_DI_COVERAGE").unwrap()];
        let gate = &city[city.find("var diffuse = pigment;").unwrap()..];
        let gate = &gate[..gate.find("// CAR_DI_LAMP").unwrap()];
        let probe = format!(
            r#"
struct RtLocalLight {{ kind: u32, range: f32, intensity: f32, cos_outer: f32 }}
struct Frame {{ copy_step: vec3f }}
struct Look {{ ao_params: vec3f }}
struct Material {{ flags: u32 }}
const F_THIN_GLASS = 1u;
const GL_ENCLOSURE = true;
var<private> rtg_a: vec4f;
var<private> rtg_b: vec4f;
var<private> rtg_c: vec4f;
var<private> rtg_d: vec4f;
var<private> rtg_n: vec4f;
var<private> rtg_k: vec4f;
var<private> rtg_di_active: bool;
var<private> sky_rdi_opaque: bool;
var<private> sky_rdi_diffuse: bool;
{common}
{proposal}
{init}
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    let i = id.x;
    if (i != 1u) {{ rtg_init(); }}
    let frame = Frame(vec3f(select(0., 1., i == 2u)));
    let look = Look(vec3f(select(0., 10., i == 3u)));
    let m = Material(F_THIN_GLASS);
    let glass = i == 4u;
    let lk_rt_is_glass = i == 5u;
    let gl_e = select(1., 0.5, i == 6u);
    let gs_wet_tun = i == 7u;
    {receiver}
    let pigment = vec3f(0.25, 0.5, 0.75);
    let kind = select(select(select(0u, 5u, i == 8u), 6u, i == 9u), 10u, i == 10u);
    let li = RtLocalLight(kind, select(4., 0.1, i == 11u), 1., 0.2);
    let d2_raw = select(0.001, 16., i == 12u);
    {gate}
    let covered = (i == 0u || i >= 8u) && !rtg_di_active;
    let traced = covered && rdi_light_eligible(li) && d2_raw < li.range * li.range;
    let visibility = select(1., 0., i == 13u);
    let direct = select(vec3f(0.), pigment * visibility, traced);
    results[2u * i] = vec4f(diffuse, select(0., 1., traced));
    results[2u * i + 1u] = vec4f(diffuse + direct, select(0., 1., rtg_di_active));
}}
"#
        );
        let rows =
            crate::metal_energy_tests::read_grid(probe, 14, 1).expect("GPU readback required");
        for (i, row) in rows.iter().enumerate() {
            let ray = !pt && matches!(i, 0 | 13);
            let rgb = [0.25, 0.5, 0.75];
            assert_eq!(
                &row[..3],
                if ray { &[0.; 3] } else { &rgb },
                "raster {i}, PT {pt}"
            );
            assert_eq!(row[3], u8::from(ray) as f32, "traced {i}, PT {pt}");
            assert_eq!(
                &row[4..7],
                if ray && i == 13 { &[0.; 3] } else { &rgb },
                "total {i}, PT {pt}"
            );
            assert_eq!(row[7], u8::from(pt && i != 1) as f32);
        }
    }
}

// Supply the G-buffer and light textures deterministically. Keep the live
// reconstruction, nearest fallback and composite arithmetic in the kernel.
#[test]
fn direct_receiver_classes_and_missing_taps_gpu() {
    let source = crate::wgsl!("../rt_composite.wgsl");
    let sample = &source[source.find("struct RcSample {").unwrap()..];
    let sample = &sample[..sample.find("};").unwrap() + 2];
    let functions = [
        "rc_value",
        "rc_multi_bounce",
        "rc_di_taps",
        "rc_di_has_light",
        "rc_upsample_restir",
    ]
    .map(|name| function(&source, name))
    .join("\n");
    let add = &source[source.find("var sample_di =").unwrap()..];
    let add = &add[..add.find("// sf:end").unwrap()];
    let kernel = format!(
        r#"
{sample}
const RC_GLASS_ALPHA = 0.85;
struct View {{ size: vec4f, restir: vec2f }}
struct Look {{ inv_view_proj: mat4x4f, cam_fwd: vec3f }}
var<private> rc_view: View;
var<private> look: Look;
var<private> test: u32;
var<private> loads: u32;
fn rc_debug() -> bool {{ return false; }}
fn read_direct(p: vec2i, level: i32) -> vec4f {{
    loads += 1u;
    if ((test == 9u && p.x == 0) || test == 12u) {{ return vec4f(65., 8., 1., 1.); }}
    return select(vec4f(1., 2., 3., 1.), vec4f(0.), test == 5u);
}}
fn read_normal(p: vec2i, level: i32) -> vec4f {{
    let glass = (test == 9u && p.x == 0) || test == 12u;
    let none = test == 3u;
    return vec4f(.5, .5, 1., select(select(.67, 1., glass), 0., none));
}}
fn read_depth(p: vec2i, level: i32) -> f32 {{
    if (test == 4u) {{ return 0.; }}
    if (test == 10u || test == 12u) {{ return .64; }} // only the nearest-depth fallback qualifies
    return .5;
}}
fn read_response(p: vec2i, level: i32) -> vec4f {{
    // The material hook attenuates the diffuse response for fog and groom coverage.
    let keep = select(select(1., .25, test == 6u), .75, test == 7u);
    return vec4f(vec3f(keep), 1.);
}}
{functions}
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {{
    test = id.x;
    rc_view = View(vec4f(2.,2.,4.,4.), vec2f(select(1.,0.,test == 11u), 1.));
    look = Look(mat4x4f(vec4f(1.,0.,0.,0.), vec4f(0.,1.,0.,0.),
        vec4f(0.,0.,1.,0.), vec4f(0.,0.,0.,1.)), vec3f(0.,0.,1.));
    let moving = test == 1u || test == 7u;
    let gn = vec4f(.5, .5, 1., select(select(.67, .333, moving), 1., test == 2u));
    let debug_view = false;
    let p = vec2i(1);
    let vd = .5;
    let n_up = vec3f(0.,0.,1.);
    var add = select(vec3f(0.), vec3f(.5), test == 8u);
    var any_term = false;
    {add}
    results[2u * test] = vec4f(add, select(0., 1., any_term));
    results[2u * test + 1u] = vec4f(f32(loads));
}}
"#
    )
    .replace("textureLoad(rc_restir_di, ", "read_direct(")
    .replace("textureLoad(rc_gb_n, ", "read_normal(")
    .replace("textureLoad(rc_depth, ", "read_depth(")
    .replace("textureLoad(rc_gb_b, ", "read_response(");
    let rows = crate::metal_energy_tests::read_grid(kernel, 13, 1).expect("GPU readback required");
    for (i, row) in rows.iter().enumerate() {
        let keep = match i {
            2..=5 | 11 | 12 => 0.,
            6 => 0.25,
            7 => 0.75,
            _ => 1.,
        };
        let specular = if i == 8 { 0.5 } else { 0. };
        for (k, &v) in row[..3].iter().enumerate() {
            let expected = specular + (k + 1) as f32 * keep;
            assert!(
                (v - expected).abs() < 1e-5,
                "case {i}, channel {k}: {v} vs {expected}"
            );
        }
        assert_eq!(row[3], u8::from(keep > 0.) as f32, "coverage {i}");
        assert_eq!(
            row[4],
            if matches!(i, 2 | 11) { 0. } else { 4. },
            "loads {i}"
        );
    }
}
