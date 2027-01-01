use crate::metal_energy_tests::read_grid;

fn shader_range<'a>(source: &'a str, start: &str, end: &str) -> &'a str {
    let start = source.find(start).expect("groom shader start");
    let end = start + source[start..].find(end).expect("groom shader end");
    &source[start..end]
}

// Exercise the production lighting functions with independently controlled
// scene receivers. An arbitrarily bright open dome represents a reflection
// visible outside an enclosure, even when none of its light reaches the hair.
#[test]
#[ignore = "native GPU groom radiance readback; run explicitly on a local adapter"]
fn hero_groom_requires_incident_light_at_every_representation() {
    let source = groom_kernel();
    let rows = read_grid(source, 8, 1).expect("a GPU adapter is required for groom readback");
    for (i, row) in rows.iter().enumerate() {
        let responses = &row[..5];
        assert!(
            responses.iter().all(|r| r.is_finite()),
            "case {i}: {responses:?}"
        );
        if [0, 1, 5, 6].contains(&i) {
            assert_eq!(responses, &[0.0; 5], "case {i}: leaked light");
        } else {
            assert!(
                responses.iter().all(|&r| r > 0.0),
                "case {i}: no light response {responses:?}"
            );
        }
        assert_eq!(
            row[1], row[2],
            "case {i}: full and reduced live curl light disagree"
        );
    }
}

fn groom_kernel() -> String {
    let common = include_str!("../people_hero_common.wgsl");
    let cards = include_str!("../people_hero_hair.wgsl");
    let strands = include_str!("../people_hero_strands.wgsl");
    [
        r#"
const SF_TRUE_DARK: bool = false;
const SF_GAME_CINEMATIC: bool = false;
const SF_OPTICS_PBR: bool = false;
const SF_PHOTOREAL: bool = false;
const HF_CROWD_LAMPS: bool = false;
const HF_PORTRAIT: bool = true;

struct FixtureLook { key: vec4f, key_dir: vec4f, rim: vec4f, rim_dir: vec4f }
struct FixtureHero { rig_info: vec4u, pos_scale: vec4f }
struct FixtureFrame { cam_pos: vec4f }
struct FixtureSky { bloom: vec4f }
struct HeroSkyLight { pos: vec3f, color: vec3f, kind: u32, cos_outer: f32 }
struct HeroVertOut { world_thick: vec4f, hero_aux: u32 }
struct IvEval { enclosure: f32 }

var<private> look: FixtureLook;
var<private> hframe: FixtureFrame;
var<private> h_instances: array<FixtureHero, 1>;
var<private> skyu: FixtureSky;
var<private> sky_lights: array<HeroSkyLight, 1>;
var<private> sky_clusters: array<u32, 1>;
var<private> key_visibility: f32;
var<private> local_light: bool;
var<private> sky_access: f32;
var<private> irradiance: vec3f;
var<private> enclosure: f32;

fn lk_luma(rgb: vec3f) -> f32 { return dot(rgb, vec3f(0.2126, 0.7152, 0.0722)); }
fn lk_ms_comp(f0: vec3f, nv: f32, rough: f32) -> vec3f { return vec3f(1.0); }
fn hero_eval_iv(world: vec3f) -> IvEval { return IvEval(enclosure); }
fn hero_sm_enclosure_iv(world: vec3f, iv: IvEval) -> f32 { return iv.enclosure; }
fn hero_slot(hero_aux: u32) -> u32 { return hero_aux; }
fn hero_sun_vis_iv(world: vec3f, ng: vec3f, dist: f32, iv: IvEval) -> f32 { return key_visibility; }
fn hero_strand_dom_vis(world: vec3f) -> f32 { return 1.0; }
fn hero_light_cluster(world: vec3f) -> vec2u { return vec2u(0, u32(local_light)); }
fn hero_local_light_e(li: HeroSkyLight, l: vec3f, d: f32) -> f32 { return 0.25; }
fn hero_indirect_irradiance_iv(world: vec3f, n: vec3f, d: f32, iv: IvEval) -> vec3f { return irradiance; }
fn hero_env_radiance_at_iv(world: vec3f, r: vec3f, rough: f32, iv: IvEval) -> vec3f { return vec3f(2.0); }
fn hero_surface_env_iv(world: vec3f, r: vec3f, rough: f32, iv: IvEval, physical: bool) -> vec3f { return vec3f(2.0); }
fn hero_apply_fog_iv(world: vec3f, color: vec3f, iv: IvEval) -> vec3f { return color; }
fn amb_on() -> bool { return true; }
fn amb_ol_on() -> bool { return true; }
fn amb_sample(world: vec3f, n: vec3f) -> vec4f { return vec4f(sky_access, 0.0, 0.0, 0.0); }
fn amb_rim_hidden(c: vec4f, d: vec3f) -> f32 { return 1.0 - c.x; }
"#,
        shader_range(common, "const HERO_JOB_REDUCED:", "const HERO_MELANIN_SHIFT:"),
        shader_range(common, "const HERO_GROOM_FLYAWAY:", "const HERO_MORPH_WEIGHT_VECS:"),
        shader_range(common, "const HERO_PI:", "struct HeroFrame"),
        shader_range(common, "const HERO_ENV_IRR_CAP:", "// World-aware environment reflection"),
        include_str!("../people_hero_collection.wgsl"),
        shader_range(cards, "const HHAIR_ETA:", "@vertex"),
        shader_range(cards, "fn hhair_gaussian(", "// 0x42/0x43"),
        shader_range(cards, "const HERO_GROOM_LOCK:", "fn hhair_filaments("),
        shader_range(cards, "fn hhair_direct(", "// Pass 1: Opaque Hair Core"),
        shader_range(strands, "struct StrandVertOut", "@vertex"),
        shader_range(strands, "fn strand_hdr(", "fn strand_is_measured("),
        shader_range(strands, "fn strand_shade(", "// Reject the other pass"),
        r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let t = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), i == 5u);
    let n = vec3f(0.0, 0.0, 1.0);
    let tint = vec3f(0.15, 0.08, 0.04);
    let world = vec3f(0.0, 1.56, 0.1);
    let dir = normalize(vec3f(0.0, 0.4, 1.0));
    hframe.cam_pos = vec4f(world + vec3f(0.0, 0.0, 3.0), 0.0);
    h_instances[0].pos_scale = vec4f(0.0, 0.0, 0.0, 1.0);
    look.key_dir = vec4f(n, 0.0);
    look.rim_dir = vec4f(dir, 0.0);

    // 0 blackout, 1 the key is blocked, 2 the same key reaches the hair,
    // 3 the subject receives diffuse bounce, 4 a registered lamp reaches it,
    // 5 end-on blackout, 6 the old rim direction is occluded, 7 it is open.
    look.key = vec4f(select(vec3f(0.0), vec3f(1.0), i == 1u || i == 2u), 0.0);
    key_visibility = select(0.0, 1.0, i == 2u);
    irradiance = select(vec3f(0.0), vec3f(0.2, 0.14, 0.09), i == 3u);
    local_light = i == 4u;
    sky_lights[0] = HeroSkyLight(world + n, vec3f(1.0, 0.8, 0.6), 0u, 0.0);
    look.rim = vec4f(select(vec3f(0.0), vec3f(1.0), i >= 6u), 0.0);
    sky_access = select(0.0, 1.0, i == 7u);

    let vertex = HeroVertOut(vec4f(world, 0.0), 0u);
    var hair = HeroHairSample(tint, 1.0, t, vec2f(1.0, 0.0), n,
        0.8, 0.5, 1.0, 0.18, 0.0, false, false, 0u);
    let card = hhair_shade(vertex, hair);
    h_instances[0].rig_info.y = HERO_JOB_PORTRAIT;
    hair.collection = true;
    let shell = hhair_shade(vertex, hair);
    h_instances[0].rig_info.y |= HERO_JOB_REDUCED;
    let reduced = hhair_shade(vertex, hair);
    h_instances[0].rig_info.y = 0u;
    var strand: StrandVertOut;
    strand.world_t = vec4f(world, 0.8);
    strand.tan_edge = vec4f(t, 0.0);
    strand.color_cov = vec4f(tint, 1.0);
    strand.smeta = vec4u(0u, 0u, pack2x16unorm(vec2f(0.44, 0.5)), 0u);
    let fiber = strand_shade(strand, false);
    let measured = strand_shade(strand, true);

    results[2u * i] = vec4f(lk_luma(card), lk_luma(shell), lk_luma(reduced), lk_luma(fiber));
    results[2u * i + 1u] = vec4f(lk_luma(measured), 0.0, 0.0, 0.0);
}
"#,
    ].join("\n")
}

// The opacity textures are deterministic so we can move across their edge
// with no scene changes. The shader computes visibility and transmission.
#[test]
#[ignore = "requires a native GPU"]
fn hero_groom_backlight_crosses_opacity_slabs_gpu() {
    let common = include_str!("../people_hero_common.wgsl");
    let visibility = shader_range(common, "fn hero_strand_dom_vis(", "// SH9")
        .replace("textureDimensions(h_strand_dom_depth)", "vec2i(256)")
        .replace(
            "textureLoad(h_strand_dom_depth, px, 0)",
            "select(1., .25, px.x >= 128)",
        )
        .replace(
            "textureSampleLevel(h_strand_dom_slab, h_samp_clamp, ",
            "slabs_at(",
        );
    let fixture = r#"
const HF_STRAND_HAIR = true;
struct Opacity { light_vp: mat4x4f, params: vec4f }
var<private> h_strand_dom_u: Opacity;
var<private> taps: u32;
fn slabs_at(uv: vec2f, mip: f32) -> vec4f {
    taps++;
    return vec4f(.1,.2,.3,.4);
}
"#;
    let shared = groom_kernel();
    let mut src = shared[..shared
        .find("@group(0) @binding(0) var<storage, read_write> results")
        .unwrap()]
        .replace(
            "fn hero_strand_dom_vis(world: vec3f) -> f32 { return 1.0; }",
            &format!("{fixture}\n{visibility}"),
        );
    src.push_str(
        r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let time = i % 8u;
    let range = array<f32,3>(.8, 3., 12.)[i / 8u];
    let depth = array<f32,8>(.75,.24,.253,.299,.364,.474,.694,.75)[time];
    let world = vec3f(select(.25,-.25,time == 0u || time == 7u),0.,depth);
    let light = normalize(vec3f(.02,.4,-1.));
    look.key_dir = vec4f(light,1.);
    look.key = vec4f(.3,.3,.3,1.);
    key_visibility = 1.;
    hframe.cam_pos = vec4f(world + vec3f(0.,0.,range),1.);
    h_strand_dom_u = Opacity(mat4x4f(vec4f(1.,0.,0.,0.),vec4f(0.,1.,0.,0.),
        vec4f(0.,0.,1.,0.),vec4f(0.,0.,0.,1.)),vec4f(1.,1.,2.,1./256.));
    let transmission = hero_strand_dom_vis(world);
    let samples = taps;
    var strand: StrandVertOut;
    strand.world_t = vec4f(world,.8);
    strand.tan_edge = vec4f(1.,0.,0.,0.);
    strand.color_cov = vec4f(.15,.08,.04,1.);
    strand.smeta = vec4u(0u,0u,pack2x16unorm(vec2f(.44,.5)),0u);
    let shaded = strand_shade(strand,true);
    h_strand_dom_u.params.z = 0.;
    let open = strand_shade(strand,true);
    results[2u*i] = vec4f(shaded,transmission);
    results[2u*i+1u] = vec4f(open,f32(samples));
}
"#,
    );
    let rows = read_grid(src, 24, 1).expect("strand transmission requires GPU readback");
    for (i, row) in rows.iter().enumerate() {
        let tau: f32 = [0., 0., 0., 0.1, 0.3, 0.6, 1., 0.][i % 8];
        let transmission = (-tau).exp();
        assert!((row[3] - transmission).abs() < 1e-5, "frame {i}: {row:?}");
        assert_eq!(row[7], if tau == 0. { 0. } else { 5. }, "slab reads {i}");
        assert!(row[4..7].iter().all(|&v| v.is_finite() && v > 0.));
        for k in 0..3 {
            assert!(
                (row[k] / row[k + 4] - transmission).abs() < 1e-4,
                "frame {i}: {row:?}"
            );
        }
    }
}
