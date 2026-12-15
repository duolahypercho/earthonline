// Shared storage layout for the cull and draw passes. Each emitted root
// carries its own full-precision pattern values, including offset sub-tufts.
struct LbTuft {
    // xyz = root world position, w = tuft blade height (m)
    pos_h: vec4<f32>,
    // default: pack2x16snorm(vec2(n.x, n.z));
    // LB_LAWN_PHOTOREAL: pack4x8snorm(vec4(n.x, n.z, edge_lean.x, edge_lean.y))
    norm_xz: u32,
    // 0..1 lush tree/canopy moisture & walkway-border richness
    lush_ring: f32,
    // anti-aliased distance width scale
    w_scale: f32,
    // deterministic tuft seed in [0, 1)
    seed: f32,
    to_crown: vec2<f32>,
    wear: vec2<f32>, // thinning, exposed soil
    dan_col: f32,
    dai_col: f32,
    weed_col: f32,
    stalk_col: f32,
    leaf_drift: f32,
// sf:NATURAL_GRASS-
    dry_k: f32,
// sf:end
// sf:NATURAL_GRASS+
    // Reuse the dry and straw words without increasing the storage stride.
    pigment: u32, // 5 bits each for R, G, B (x20) and dry-tip share (x31)
// sf:end
    clover_p: f32,
// sf:NATURAL_GRASS-
    straw_f: f32,
// sf:end
// sf:NATURAL_GRASS+
    growth: u32, // mowing direction xy, lay and clump density
// sf:end
};

fn lb_turn(q: vec2<f32>, a: f32) -> vec2<f32> {
    let c = cos(a);
    let s = sin(a);
    return vec2<f32>(q.x * c - q.y * s, q.x * s + q.y * c);
}

fn lb_hash2(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(0.1031, 0.1030));
    let d = dot(q, q.yx + 33.33);
    return fract((q.x + q.y) * d);
}

fn lb_noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = lb_hash2(i);
    let b = lb_hash2(i + vec2<f32>(1.0, 0.0));
    let c = lb_hash2(i + vec2<f32>(0.0, 1.0));
    let d = lb_hash2(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn lb_field(q: vec2<f32>, s0: f32, seed: f32) -> f32 {
    let a = lb_noise2(lb_turn(q / s0, 0.64 + seed) + vec2<f32>(seed * 3.1, seed * 1.7));
    let b = lb_noise2(lb_turn(q / (s0 * 0.37), 1.07 + seed) + vec2<f32>(seed * 5.3, 2.9));
    return a * 0.65 + b * 0.35;
}

fn lb_is_median(p: vec2<f32>) -> bool {
    return p.x > -588.0 && p.x < -556.0 && p.y > 1845.0 && p.y < 2175.0;
}

fn lb_warp(p: vec2<f32>) -> vec2<f32> {
    let wp = lb_turn(p / 29.0, 0.4);
    return p + (vec2<f32>(lb_noise2(wp + vec2<f32>(1.7, 9.2)), lb_noise2(wp + vec2<f32>(6.3, 2.8))) - 0.5) * 14.0;
}

// sf:NATURAL_GRASS-
fn lb_pack_pbr(t: ptr<function, LbTuft>, col_rgb: vec3<f32>, yellow_k: f32, grass_cover: f32, broadleaf_k: f32, valid: f32) {
    let c_bits = pack4x8unorm(vec4<f32>(clamp(col_rgb * 5.0, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(valid, 0.0, 1.0)));
    let m_bits = pack4x8unorm(vec4<f32>(clamp(yellow_k, 0.0, 1.0), clamp(grass_cover, 0.0, 1.0), clamp(broadleaf_k, 0.0, 1.0), 0.0));
    (*t).dry_k = bitcast<f32>(c_bits);
    (*t).straw_f = bitcast<f32>(m_bits);
}

fn lb_unpack_pbr_col(t: LbTuft) -> vec4<f32> {
    let u = unpack4x8unorm(bitcast<u32>(t.dry_k));
    return vec4<f32>(u.rgb * 0.2, u.a);
}

fn lb_unpack_pbr_meta(t: LbTuft) -> vec3<f32> {
    return unpack4x8unorm(bitcast<u32>(t.straw_f)).xyz;
}
// sf:end
// sf:NATURAL_GRASS+
fn lb_pack_pbr(t: ptr<function, LbTuft>, col_rgb: vec3<f32>, yellow_k: f32, grass_cover: f32, broadleaf_k: f32, valid: f32) {
    let c_bits = pack4x8unorm(vec4<f32>(clamp(col_rgb * 5.0, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(valid, 0.0, 1.0)));
    let m_bits = pack4x8unorm(vec4<f32>(clamp(yellow_k, 0.0, 1.0), clamp(grass_cover, 0.0, 1.0), clamp(broadleaf_k, 0.0, 1.0), 0.0));
    (*t).pigment = c_bits;
    (*t).growth = m_bits;
}

fn lb_unpack_pbr_col(t: LbTuft) -> vec4<f32> {
    let u = unpack4x8unorm(t.pigment);
    return vec4<f32>(u.rgb * 0.2, u.a);
}

fn lb_unpack_pbr_meta(t: LbTuft) -> vec3<f32> {
    return unpack4x8unorm(t.growth).xyz;
}
// sf:end
