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
