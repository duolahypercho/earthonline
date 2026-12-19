// A single subject in the existing key-light frame. The depth pass uses
// HeroShadowView and the same morphed and skinned vertices as cascade zero.
struct HeroInset {
    light_vp: mat4x4<f32>,
    // x = compact draw slot, y = near weight, z = metres/texel, w = reciprocal depth span
    params: vec4<f32>,
};
@group(0) @binding(30) var h_inset_depth: texture_depth_2d;
@group(0) @binding(31) var<uniform> h_inset: HeroInset;

fn hero_inset_limit(world: vec3<f32>, ng: vec3<f32>, slot: u32) -> f32 {
    return hero_inset_receiver(world, ng, slot, false);
}

fn hero_inset_receiver(world: vec3<f32>, ng: vec3<f32>, slot: u32, globe: bool) -> f32 {
    let p = h_inset.params;
    if (p.y <= 0.0 || f32(slot) != p.x || look.key_dir.w <= 0.0) {
        return 1.0;
    }
    let nl = clamp(dot(ng, look.key_dir.xyz), 0.0, 1.0);
    // Move the receiver by up to two shadow texels along its geometric
    // normal at grazing incidence. Keep bias in subject units, not city units.
    let offset = select(ng * (2.0 * p.z * sqrt(1.0 - nl * nl)), vec3<f32>(0.0), globe);
    let c = (h_inset.light_vp * vec4<f32>(world + offset, 1.0)).xyz;
    let edge = max(max(abs(c.x), abs(c.y)), abs(c.z * 2.0 - 1.0));
    if (edge >= 1.0) { return 1.0; }
    let uv = c.xy * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    let weight = p.y * (1.0 - smoothstep(0.85, 0.98, edge));
    if (globe) {
        // Only skin casts into this map. The separate globe cannot shadow
        // itself. A skin bias or wide filter leaks sun across the lid margin.
        let contact = textureSampleCompareLevel(h_inset_depth, lk_shadow_cmp, uv, c.z);
        return mix(1.0, contact, weight);
    }
    let z = c.z - 0.6 * p.z * p.w;
    let step_uv = 1.0 / f32(textureDimensions(h_inset_depth).x);
    var visibility = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let delta = vec2<f32>(f32(i & 1u), f32(i >> 1u)) - vec2<f32>(0.5);
        visibility += textureSampleCompareLevel(h_inset_depth, lk_shadow_cmp, uv + delta * step_uv, z);
    }
    return mix(1.0, 0.25 * visibility, weight);
}
