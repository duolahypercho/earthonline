use crate::metal_energy_tests::read_grid;

fn shader_range<'a>(source: &'a str, start: &str, end: &str) -> &'a str {
    let start = source.find(start).expect("receiver shader start");
    let end = start + source[start..].find(end).expect("receiver shader end");
    &source[start..end]
}

#[test]
#[ignore = "native GPU wet-eye and room radiance readback; run explicitly on a local adapter"]
fn hero_optical_receivers_bound_an_unlit_room_and_stale_eye_probe() {
    let common = include_str!("../people_hero_common.wgsl");
    let eye = include_str!("../people_hero_eye.wgsl");
    let collection = include_str!("../people_hero_collection.wgsl");
    let interior = include_str!("../interior_volumes.wgsl");
    let ambient = shader_range(
        common,
        "fn hero_indirect_irradiance_iv",
        "fn hero_indirect_irradiance(",
    );
    // This fixture has no previous frame. Preserve the production room
    // receiver and use the same terminal nonnegative radiance clamp.
    let ambient = shader_range(
        ambient,
        "fn hero_indirect_irradiance_iv",
        "    // 5-tap denoised",
    );
    let source = [
        r#"
const HERO_PI: f32 = 3.14159265;
const SF_INTERIOR_VOLUMES: bool = true;
const SF_ENCLOSED_LIGHT: bool = true;
const IV_PARALLAX_PROBE: u32 = 16u;
const HF_NPC_REALISM: bool = false;
const HF_HERO_PROBE: bool = true;
const HEYE_CORNEA_F0: f32 = 0.025;
const HEYE_SOURCE_F0: f32 = 0.02;
struct Look {
    key: vec4f, key_dir: vec4f, env_class: vec4f, ambient: vec4f,
    hemi_sky: vec4f, hemi_ground: vec4f,
}
struct IvEval {
    seal_sky: f32, weight: f32, flags: u32, ambient_floor: vec4f,
    probe_box_min: vec4f, probe_box_max: vec4f,
}
var<private> look: Look;
var<private> legacy_enclosure: f32;
var<private> volumes: bool;
var<private> probe_enabled: bool;

fn lk_luma(rgb: vec3f) -> f32 { return dot(rgb, vec3f(0.2126, 0.7152, 0.0722)); }
fn lk_phys() -> f32 { return 1.0; }
fn hero_sh(n: vec3f) -> vec3f { return vec3f(0.0); }
fn hero_env_radiance(r: vec3f, rough: f32, physical: bool) -> vec3f { return look.hemi_sky.xyz; }
fn iv_enabled() -> bool { return volumes; }
fn hero_legacy_sm_enclosure(world: vec3f) -> f32 { return legacy_enclosure; }
fn hero_sm_env_rad(r: vec3f, sm_base: f32) -> vec3f { return vec3f(sm_base); }
fn hero_pg_sample_interior(world: vec3f, r: vec3f, rough: f32, lo: vec3f, hi: vec3f, slot: f32) -> vec4f {
    return vec4f(0.0);
}
fn amb_on() -> bool { return false; }
fn amb_sample(world: vec3f, n: vec3f) -> vec4f { return vec4f(0.0); }
fn amb_irradiance(c: vec4f, n: vec3f, e: vec3f) -> vec3f { return vec3f(0.0); }
fn hero_probe_sample(r: vec3f, rough: f32) -> vec4f {
    return select(vec4f(0.0), vec4f(2.0, 1.0, 1.0, 1.0), probe_enabled);
}
fn hero_ggx(n: vec3f, v: vec3f, l: vec3f, f0: vec3f, rough: f32) -> vec3f { return f0; }
"#,
        shader_range(common, "const HERO_ENV_IRR_CAP:", "// World-aware environment reflection"),
        shader_range(common, "fn hero_surface_env_iv", "fn hero_env_radiance_at(world"),
        shader_range(interior, "fn iv_env_fallback(", "// Higher-contrast architectural"),
        shader_range(eye, "fn heye_cornea_sun_env(", "// Single clustered local light catchlight"),
        shader_range(eye, "fn heye_source_environment(", "struct HeroEyeSurface"),
        shader_range(collection, "fn collection_fresnel(", "// ShadingModels.ush ClothBxDF"),
        ambient,
        "    return max(irr, vec3<f32>(0.0));\n}\n",
        r#"
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let world = vec3f(0.0);
    let n = vec3f(0.0, 0.0, 1.0);
    let lit = vec3f(0.25, 0.15, 0.08);
    look.hemi_sky = vec4f(lit, 0.0);
    look.ambient = vec4f(0.0);
    look.key_dir = vec4f(n, 0.0);
    look.key = vec4f(select(vec3f(0.0), vec3f(1.0), i == 3u), 1.0);
    probe_enabled = i != 4u;
    let sealed = i <= 1u;
    volumes = i != 5u;
    legacy_enclosure = select(0.0, 1.0, !volumes);
    let room = IvEval(f32(sealed), f32(sealed), 0u,
              vec4f(1.0, 0.9, 0.8, select(0.0, 0.2, i == 1u)), vec4f(0.0), vec4f(0.0));
    let half_r = 0.075;
    let irradiance = hero_indirect_irradiance_iv(world, n, 1.0, room);
    let enclosure = max(room.seal_sky, legacy_enclosure);
    let env = hero_surface_env_iv(world, n, half_r, room, true);
    // A briefly stale probe is lit near the eye while its receiver is in darkness.
    let eye_irr = select(irradiance, vec3f(0.0), i == 2u || i == 3u);
    let vis = select(0.0, 1.0, i == 3u);
    let legacy = heye_cornea_sun_env(world, n, n, 1.0, half_r, vis, enclosure, room, false, eye_irr);
    let source = heye_source_environment(world, n, n, half_r, enclosure, room, eye_irr);
    let mapped = heye_cornea_sun_env(world, n, n, 1.0, half_r, vis, enclosure, room, true, eye_irr);
    results[2u * i] = vec4f(lk_luma(irradiance), lk_luma(env), lk_luma(legacy), lk_luma(source));
    results[2u * i + 1u] = vec4f(lk_luma(mapped), 0.0, 0.0, 0.0);
}
"#,
    ].join("\n");
    let rows =
        read_grid(source, 6, 1).expect("a GPU adapter is required for optical receiver readback");
    for row in &rows {
        assert!(row.iter().all(|v| v.is_finite() && *v >= 0.0), "{row:?}");
    }
    // No ambient source is registered in either kind of sealed volume.
    assert_eq!(&rows[0][..5], &[0.0; 5]);
    assert_eq!(&rows[5][..5], &[0.0; 5]);
    assert!(
        rows[1][..5].iter().all(|v| *v > 0.0),
        "authored room irradiance"
    );
    assert!(rows[2][..2].iter().all(|v| *v > 0.0), "open environment");
    assert_eq!(
        &rows[2][2..5],
        &[0.0; 3],
        "stale bright probe at a dark eye"
    );
    assert!(
        rows[3][2] > 0.0 && rows[3][4] > 0.0,
        "reachable key remains a catchlight"
    );
    assert_eq!(rows[3][3], 0.0, "source environment stays dark");
    assert!(
        rows[4][..5].iter().all(|v| *v > 0.0),
        "reflected light without a probe"
    );
}
