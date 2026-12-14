// Per-hero hoisted 6-tap street ground-bounce irradiance (`people_hero.rs`).
//
// Prepended with `look_common.wgsl` (which provides `Look`, `Sky`, `lk_luma`).
// Computes the 0.9 m foot-ring ground bounce ONCE per active hero (<= 64 threads,
// 1 workgroup) instead of 6x `lk_ao_z` + 6x `sky_prev` fetches per fragment in
// `people_hero_skin.wgsl` (`hskin_ground_bounce`).

const HERO_GB_PI: f32 = 3.14159265;

struct HeroGbDispatch {
    counts: vec4<u32>,
    baked: vec4<u32>,
    wind_time: vec4<f32>,
};

struct HeroGbInstance {
    pos_scale: vec4<f32>,
    rot: vec4<f32>,
    mesh_slice: vec4<u32>,
    rig_info: vec4<u32>,
    physiology: vec4<f32>,
    eye_target: vec4<f32>,
    hair_dynamics: vec4<f32>,
    hair_tint: vec4<f32>,
};

@group(0) @binding(0) var<uniform> gb_dispatch: HeroGbDispatch;
@group(0) @binding(1) var<storage, read> gb_instances: array<HeroGbInstance>;
@group(0) @binding(2) var<storage, read_write> gb_out: array<vec4<f32>>;

// Subset of LookGpu::main_bind_group_layout() with COMPUTE stage visibility.
@group(1) @binding(0) var<uniform> look: Look;
@group(1) @binding(4) var lk_ao_z: texture_2d<f32>;
@group(1) @binding(5) var lk_ao_samp: sampler;
@group(1) @binding(6) var<uniform> skyu: Sky;
@group(1) @binding(10) var sky_prev: texture_2d<f32>;

@compute @workgroup_size(64)
fn hero_ground_bounce_cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= gb_dispatch.counts.x || slot >= arrayLength(&gb_out)) {
        return;
    }
    if (look.ao_params.x < 0.5) {
        gb_out[slot] = vec4<f32>(0.0);
        return;
    }
    let foot = gb_instances[slot].pos_scale.xyz;
    let dims = vec2<i32>(textureDimensions(lk_ao_z));
    var sum = vec3<f32>(0.0);
    var found = 0.0;
    let cap = min(1.4, 0.65 / max(look.key.w, 0.25)) * mix(1.0, 0.72, clamp(skyu.wet.x, 0.0, 1.0));
    for (var k = 0u; k < 6u; k = k + 1u) {
        let a = (f32(k) + 0.5) * (2.0 * HERO_GB_PI / 6.0);
        let p = foot + vec3<f32>(cos(a) * 0.9, 0.02, sin(a) * 0.9);
        let clip = look.ao_vp * vec4<f32>(p, 1.0);
        if (clip.w <= 1e-3) {
            continue;
        }
        let uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
        if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
            continue;
        }
        let z = textureLoad(lk_ao_z, clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), dims - 1), 0).r;
        let zr = dot(p - look.ao_cam.xyz, look.ao_fwd.xyz);
        if (z <= 0.0 || abs(zr - z) > 0.2 + 0.02 * zr) {
            continue;
        }
        let tap = max(textureSampleLevel(sky_prev, lk_ao_samp, uv, 0.0).rgb, vec3<f32>(0.0));
        let tl = lk_luma(tap);
        let soft = tl / (1.0 + tl / max(cap, 0.05));
        sum = sum + tap * (soft / max(tl, 1e-4));
        found = found + 1.0;
    }
    if (found < 1.0) {
        gb_out[slot] = vec4<f32>(0.0);
        return;
    }
    let rgb = (HERO_GB_PI * sum / found - look.hemi_ground.xyz) * (found / 6.0);
    gb_out[slot] = vec4<f32>(rgb, found);
}
