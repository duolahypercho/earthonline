// Read the specialized production wall and ground paths against known angular
// shares. Only the baked texture lookup and the lighting rig are synthetic.
#[test]
fn visible_bounce_gpu_keeps_ground_return_and_uses_only_the_uncovered_fallback() {
    fn section<'a>(text: &'a str, start: &str, end: &str) -> &'a str {
        let rest = &text[text.find(start).unwrap()..];
        &rest[..rest.find(end).unwrap()]
    }
    for visible_bounce in [false, true] {
        let f = ShaderFeatures {
            aaa_buildings: crate::look::AAA_BOUNCE,
            visible_bounce,
            ..ShaderFeatures::NONE
        };
        let (light, ambient) = with_shader_features(f, || {
            (sf_select(crate::wgsl!("look_light.wgsl")), sf_select(crate::wgsl!("ambient.wgsl")))
        });
        let mut src = format!("const OL_MIN_STREET_SKY: f32 = {};\n", eo_look::occluder::MIN_STREET_SKY);
        src += r#"
const LK_PI = 3.14159265359;
const AMB_SHADER_LEVELS = 1u;
const AMB_OPEN = vec4f(0.5, 0., 0.5, 0.);
const AMB_LOBE_SKY_ALBEDO = 0.0;
const EO_LIGHT_ENV_ACTIVE = false;
const EO_LIGHT_BOUNCE_GAIN = 1.;
const EO_FLOOR_BOUNCE_GAIN = 1.;
const SF_AAA_BOUNCE = true;
const SF_PHOTOREAL = false;
const SF_GAME_CINEMATIC = false;
const amb_vg = 1.;
struct Probe { cover: f32 }
var<private> pgs: Probe;
const pg = false;
fn fa_run() -> u32 { return 0u; }
fn fa_probe_on() -> bool { return false; }
fn lk_phys() -> f32 { return 1.; }
fn transport_fast() -> bool { return true; }
struct TestRig {
    shadow_tint: vec4f, tw2: vec4f, sh: array<vec4f,4>,
    sun: vec4f, key: vec4f, beam: vec4f,
    hemi_ground: vec4f, hemi_sky: vec4f, ambient: vec4f, lx: array<vec4f,28>,
}
struct AmbGround { g: vec4f, w: f32 }
var<private> look: TestRig;
var<private> skyu: TestRig;
var<private> cell: AmbGround;
var<private> skylight: vec4f;
var<private> lobe: vec3f;
fn lk_sh(d: vec3f) -> vec3f { return lobe; }
fn lk_cloud_t(p: vec3f, t: ptr<function, f32>) -> f32 { return 1.; }
fn amb_ol_on() -> bool { return false; }
fn amb_lobe_sky() -> vec3f { return vec3f(0.); }
fn amb_ground(p: vec3f, ng: vec3f) -> AmbGround { return cell; }
fn amb_sample_ground(p: vec3f, ng: vec3f, n: vec3f) -> vec4f { return skylight; }
"#;
        // No cloud cover or directional sky in this rig. Neither sky
        // correction should change the measured ground return.
        src += section(crate::wgsl!("look_common.wgsl"), "fn transport_enabled(", "\n}");
        src += "\n}\n";
        for name in ["fn lk_overcast_sky(", "fn lk_sky_covariance("] {
            src += section(&light, name, "\n}");
            src += "\n}\n";
        }
        for name in ["fn amb_vis(", "fn amb_bounce("] {
            src += section(&ambient, name, "\n}");
            src += "\n}\n";
        }
        src += r#"
fn amb_irradiance(a: vec4f, n: vec3f, e: vec3f) -> vec3f {
    return e * amb_vis(a, n);
}
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    look.sun = vec4f(0.6,0.8,0.,0.);
    look.key = vec4f(1.);
    look.lx[27].y = 6.;
    skyu.beam = vec4f(1.);
    if (i != 12u) { look.lx[0] = vec4f(0.,0.8,0.4,0.2); }
    let world = vec3f(-3000.,2.,0.);
    let n = vec3f(-1.,0.,0.);
    let ng = n;
    let v = -look.sun.xyz;
    let env_i = 1.;
    let env_e = vec3f(0.4);
    let amb = i != 11u;
    var irr = env_e * 0.5;
    var cloud_t = -1.;
    let coverage = select(min(f32(i)*0.25, 1.), 0., i == 7u);
    let ground = select(0.25, 0., i == 5u || i == 6u);
    cell = AmbGround(vec4f(coverage * ground, 0., 0., 0.), coverage);
    skylight = AMB_OPEN;
    if (i == 6u || i == 7u || i == 13u) { skylight = vec4f(0.); }
    if (i == 9u) { skylight *= 0.25; }
    if (i == 14u) { skylight = vec4f(0.3,0.45,0.3,0.); }
    lobe = env_e + select(vec3f(0.), vec3f(0.3), i == 8u || i == 9u || i == 14u);
"#;
        src += section(&light, "    var av = AMB_OPEN;", "    if (sky_ground_light_on())");
        src += r#"
    let key = select(vec3f(0.), vec3f(0.4), i == 10u);
    let sf_dist = 10.;
    let sf_open = (1.-0.45)/0.95;
    let sf_sky_vis = (1.-0.45)/0.80;
    let wall_w = 1.;
    let ao_d = 1.;
    let diffuse = vec3f(1.);
    let spec_occ = 1.;
    var indirect_d = irr / LK_PI;
    var indirect_s = vec3f(0.);
"#;
        src += section(&light, "        if (SF_AAA_BOUNCE &&", "    } else if (SF_AAA_BRDF && !glass");
        src += r#"
    results[2u*i] = vec4f(indirect_d * LK_PI, indirect_s.r);
    results[2u*i+1u] = vec4f(irr,1.);
}
"#;
        let Some(rows) = read_grid(src, 15, 1) else { return };
        let close = |a: f32, b: f32| assert!((a-b).abs() < 2e-5, "{a} != {b}, visible={visible_bounce}");
        for (i, row) in rows.iter().enumerate() {
            let coverage = if matches!(i, 7 | 11 | 12) { 0. } else { (i as f32 * 0.25).min(1.) };
            let open = match i { 6 | 7 | 13 | 14 => 0., 9 => 0.25, _ => 1. };
            for c in 0..3 {
                let ground = if matches!(i, 5 | 6) { 0. } else { [0.2,0.1,0.05][c] * coverage };
                close(row[4+c], 0.2 * open + ground);
                if visible_bounce {
                    let fallback = if i == 7 { 0. } else { 0.8 * [0.15,0.13,0.11][c] * (1.-coverage) };
                    let contrast = if matches!(i, 8 | 9) { 0.3 * open * 0.18 / std::f32::consts::PI } else { 0. };
                    close(row[c], row[4+c] + fallback + contrast);
                }
            }
        }
        if visible_bounce {
            for i in [4,5,6,7,13,14] { close(rows[i][3], 0.); }
            assert!(rows[8][3] > rows[9][3] && rows[9][3] > 0. && rows[10][3] > 0.);
        } else {
            // Negative controls: the old path adds a full street estimate
            // over resident dark ground, and a rim even with a blocked sun.
            assert!(rows[5][0] - rows[5][4] > 0.12);
            assert!(rows[6][0] > 0.12 && rows[6][3] > 0.);
        }
    }
}
