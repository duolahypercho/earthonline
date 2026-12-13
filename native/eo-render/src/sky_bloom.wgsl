// bloom (appended to look_common.wgsl). The JS post chain's bloom
// (post-chain.js with three's BloomNode): the bright pass
// `texel x smoothstep(T, T + 0.55 T, luma)` with T re-solved each frame
// (2.101 / exposure: the display knee 0.965 on the tone curve), the source
// ceiling (each tap held to 4 T so the sun disc cannot flood it), five
// levels from half resolution down, composited with the JS weights
// (strength 0.26 x mix(f, 1.2 - f, radius 0.22), f = 1.0 .. 0.2). The
// pyramid is a 13-tap downsample and a tent upsample (Jimenez 2014) instead
// of three's separable Gaussians: the same footprint per level for a fraction
// of the taps.

@group(0) @binding(0) var<uniform> skyu: Sky;
@group(0) @binding(1) var bl_src: texture_2d<f32>;
@group(0) @binding(2) var bl_add: texture_2d<f32>;
@group(0) @binding(3) var bl_lin: sampler;
@group(0) @binding(4) var bl_dst: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var<uniform> bl_level: vec4<f32>;
// (`--cine-camera`) camera meter state (`CamState`: `[1]` = gain, `[4]` = init);
// bound to a 64-byte identity buffer (`gain = 1.0`) when the camera model is off.
@group(0) @binding(6) var<storage, read> bl_cam_state: array<f32>;

fn bl_cam_gain() -> f32 {
    if (arrayLength(&bl_cam_state) < 5u) {
        return 1.0;
    }
    let init = bl_cam_state[4];
    let gain = bl_cam_state[1];
    if (init > 0.5 && gain > 0.0 && gain == gain) {
        return clamp(gain, 0.0625, 16.0);
    }
    return 1.0;
}

fn bl_karis_w(c: vec3<f32>, norm_scale: f32) -> f32 {
    let l = dot(max(c, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722)) * norm_scale;
    return 1.0 / (1.0 + max(l, 0.0));
}

/// Karis (2014) partial luminance-weighted 5-subquad average over the 13 downsample taps.
/// Suppresses isolated 1-pixel specular fireflies (~4:1) while preserving uniform bright regions.
fn bl_karis_combine(
    a: vec3<f32>, b: vec3<f32>, c: vec3<f32>,
    d: vec3<f32>, e: vec3<f32>, f: vec3<f32>,
    g: vec3<f32>, h: vec3<f32>, i: vec3<f32>,
    j: vec3<f32>, k: vec3<f32>, l: vec3<f32>, m: vec3<f32>,
    norm_scale: f32,
) -> vec3<f32> {
    let g0 = (j + k + l + m) * 0.25;
    let g1 = (a + b + d + e) * 0.25;
    let g2 = (b + c + e + f) * 0.25;
    let g3 = (d + e + g + h) * 0.25;
    let g4 = (e + f + h + i) * 0.25;
    let w0 = bl_karis_w(g0, norm_scale) * 0.5;
    let w1 = bl_karis_w(g1, norm_scale) * 0.125;
    let w2 = bl_karis_w(g2, norm_scale) * 0.125;
    let w3 = bl_karis_w(g3, norm_scale) * 0.125;
    let w4 = bl_karis_w(g4, norm_scale) * 0.125;
    return (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / max(w0 + w1 + w2 + w3 + w4, 1e-6);
}

fn bl_tap(uv: vec2<f32>, ceiling: bool) -> vec3<f32> {
    var c = max(textureSampleLevel(bl_src, bl_lin, uv, 0.0).rgb, vec3<f32>(0.0));
    if (any(c != c)) {
        c = vec3<f32>(0.0);
    }
    if (ceiling) {
        let cap = skyu.bloom.x * skyu.bloom_w2.y;
        let m = max(c.r, max(c.g, c.b));
        c = c * (cap / max(m, cap));
    }
    return c;
}

fn bl_down13(uv: vec2<f32>, t: vec2<f32>, ceiling: bool) -> vec3<f32> {
    let a = bl_tap(uv + t * vec2<f32>(-2.0, -2.0), ceiling);
    let b = bl_tap(uv + t * vec2<f32>(0.0, -2.0), ceiling);
    let c = bl_tap(uv + t * vec2<f32>(2.0, -2.0), ceiling);
    let d = bl_tap(uv + t * vec2<f32>(-2.0, 0.0), ceiling);
    let e = bl_tap(uv, ceiling);
    let f = bl_tap(uv + t * vec2<f32>(2.0, 0.0), ceiling);
    let g = bl_tap(uv + t * vec2<f32>(-2.0, 2.0), ceiling);
    let h = bl_tap(uv + t * vec2<f32>(0.0, 2.0), ceiling);
    let i = bl_tap(uv + t * vec2<f32>(2.0, 2.0), ceiling);
    let j = bl_tap(uv + t * vec2<f32>(-1.0, -1.0), ceiling);
    let k = bl_tap(uv + t * vec2<f32>(1.0, -1.0), ceiling);
    let l = bl_tap(uv + t * vec2<f32>(-1.0, 1.0), ceiling);
    let m = bl_tap(uv + t * vec2<f32>(1.0, 1.0), ceiling);
    return e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
}

/// (`--cine-camera`) a tap's share the lens spreads (cine_post.rs `cam_bloom_part`).
fn bl_cam_tap(uv: vec2<f32>, e: f32) -> vec3<f32> {
    var c = max(textureSampleLevel(bl_src, bl_lin, uv, 0.0).rgb, vec3<f32>(0.0));
    if (any(c != c)) {
        c = vec3<f32>(0.0);
    }
    return cam_bloom_part(c, e);
}

/// (`--cine-camera`) the 13-tap downsample of the taps' shares (each tap mapped
/// before it is averaged: a glint keeps its own share, it does not lend it to its
/// neighbours).
fn bl_cam_down13(uv: vec2<f32>, t: vec2<f32>, e: f32) -> vec3<f32> {
    let a = bl_cam_tap(uv + t * vec2<f32>(-2.0, -2.0), e);
    let b = bl_cam_tap(uv + t * vec2<f32>(0.0, -2.0), e);
    let c = bl_cam_tap(uv + t * vec2<f32>(2.0, -2.0), e);
    let d = bl_cam_tap(uv + t * vec2<f32>(-2.0, 0.0), e);
    let f = bl_cam_tap(uv + t * vec2<f32>(2.0, 0.0), e);
    let g = bl_cam_tap(uv + t * vec2<f32>(-2.0, 2.0), e);
    let h = bl_cam_tap(uv + t * vec2<f32>(0.0, 2.0), e);
    let i = bl_cam_tap(uv + t * vec2<f32>(2.0, 2.0), e);
    let j = bl_cam_tap(uv + t * vec2<f32>(-1.0, -1.0), e);
    let k = bl_cam_tap(uv + t * vec2<f32>(1.0, -1.0), e);
    let l = bl_cam_tap(uv + t * vec2<f32>(-1.0, 1.0), e);
    let m = bl_cam_tap(uv + t * vec2<f32>(1.0, 1.0), e);
    return bl_cam_tap(uv, e) * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
}

/// (`--bloom-karis`) per-tap ceiling, 16x-threshold cap and soft knee before downsampling.
fn bl_prefilter_tap(uv: vec2<f32>, th: f32) -> vec3<f32> {
    var c = bl_tap(uv, true);
    let cl = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    c = c * min(1.0, 16.0 * th / max(cl, 1e-6));
    let w = smoothstep(th, th + skyu.bloom.y * th, dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)));
    return c * w;
}

/// (`--bloom-karis`) 13-tap prefilter with per-tap soft knee + Karis partial average.
fn bl_karis_prefilter13(uv: vec2<f32>, t: vec2<f32>, th: f32) -> vec3<f32> {
    let a = bl_prefilter_tap(uv + t * vec2<f32>(-2.0, -2.0), th);
    let b = bl_prefilter_tap(uv + t * vec2<f32>(0.0, -2.0), th);
    let c = bl_prefilter_tap(uv + t * vec2<f32>(2.0, -2.0), th);
    let d = bl_prefilter_tap(uv + t * vec2<f32>(-2.0, 0.0), th);
    let e = bl_prefilter_tap(uv, th);
    let f = bl_prefilter_tap(uv + t * vec2<f32>(2.0, 0.0), th);
    let g = bl_prefilter_tap(uv + t * vec2<f32>(-2.0, 2.0), th);
    let h = bl_prefilter_tap(uv + t * vec2<f32>(0.0, 2.0), th);
    let i = bl_prefilter_tap(uv + t * vec2<f32>(2.0, 2.0), th);
    let j = bl_prefilter_tap(uv + t * vec2<f32>(-1.0, -1.0), th);
    let k = bl_prefilter_tap(uv + t * vec2<f32>(1.0, -1.0), th);
    let l = bl_prefilter_tap(uv + t * vec2<f32>(-1.0, 1.0), th);
    let m = bl_prefilter_tap(uv + t * vec2<f32>(1.0, 1.0), th);
    return bl_karis_combine(a, b, c, d, e, f, g, h, i, j, k, l, m, 1.0 / max(th, 1e-4));
}

/// (`--cine-camera`, `--bloom-karis`) 13-tap camera bloom downsample with Karis partial average.
fn bl_karis_cam_down13(uv: vec2<f32>, t: vec2<f32>, e_exp: f32) -> vec3<f32> {
    let a = bl_cam_tap(uv + t * vec2<f32>(-2.0, -2.0), e_exp);
    let b = bl_cam_tap(uv + t * vec2<f32>(0.0, -2.0), e_exp);
    let c = bl_cam_tap(uv + t * vec2<f32>(2.0, -2.0), e_exp);
    let d = bl_cam_tap(uv + t * vec2<f32>(-2.0, 0.0), e_exp);
    let e = bl_cam_tap(uv, e_exp);
    let f = bl_cam_tap(uv + t * vec2<f32>(2.0, 0.0), e_exp);
    let g = bl_cam_tap(uv + t * vec2<f32>(-2.0, 2.0), e_exp);
    let h = bl_cam_tap(uv + t * vec2<f32>(0.0, 2.0), e_exp);
    let i = bl_cam_tap(uv + t * vec2<f32>(2.0, 2.0), e_exp);
    let j = bl_cam_tap(uv + t * vec2<f32>(-1.0, -1.0), e_exp);
    let k = bl_cam_tap(uv + t * vec2<f32>(1.0, -1.0), e_exp);
    let l = bl_cam_tap(uv + t * vec2<f32>(-1.0, 1.0), e_exp);
    let m = bl_cam_tap(uv + t * vec2<f32>(1.0, 1.0), e_exp);
    return bl_karis_combine(a, b, c, d, e, f, g, h, i, j, k, l, m, e_exp / max(CAM_BLOOM_MIST, 1e-4));
}

/// (`--anamorphic-lens`) Strictly thresholded high-luminance emitter energy (exposed units)
/// stored in the unused alpha channel of Level 0 (`bloom_tex.a`): returns 0 on sunlit stone,
/// clouds, and sky while passing sun glints on glass/water/chrome, streetlamps, oncoming
/// headlights, crimson neon signs, glowing beacon towers, and backlit clock dials.
fn bl_ana_energy(c: vec3<f32>, e_exp: f32) -> f32 {
    let night_w = clamp(max(skyu.night.x, skyu.night.z), 0.0, 1.0);
    let golden_w = (1.0 - night_w) * (1.0 - smoothstep(0.14, 0.44, skyu.atmo.y)) * smoothstep(-0.04, 0.06, skyu.atmo.y);
    let l_exp = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)) * e_exp;
    let m_exp = max(c.r, max(c.g, c.b)) * e_exp;
    let l_eff = max(l_exp, ANA_STREAK_PEAK_K * m_exp);
    let day_lo = mix(ANA_STREAK_THR_DAY.x, ANA_STREAK_THR_GOLDEN.x, golden_w);
    let day_hi = mix(ANA_STREAK_THR_DAY.y, ANA_STREAK_THR_GOLDEN.y, golden_w);
    let thr_lo = mix(day_lo, ANA_STREAK_THR_NIGHT.x, night_w);
    let thr_hi = mix(day_hi, ANA_STREAK_THR_NIGHT.y, night_w);
    let gate = smoothstep(thr_lo, thr_hi, l_eff);
    let over = max(l_eff - thr_lo, 0.0) * gate;
    return select(over, ANA_STREAK_SOFT_CAP * (1.0 + log(over / ANA_STREAK_SOFT_CAP)), over > ANA_STREAK_SOFT_CAP);
}

fn bl_cam_tap_ana(uv: vec2<f32>, e: f32) -> vec4<f32> {
    var c = max(textureSampleLevel(bl_src, bl_lin, uv, 0.0).rgb, vec3<f32>(0.0));
    if (any(c != c)) {
        c = vec3<f32>(0.0);
    }
    return vec4<f32>(cam_bloom_part(c, e), bl_ana_energy(c, e));
}

fn bl_karis_combine_ana(
    a: vec4<f32>, b: vec4<f32>, c: vec4<f32>,
    d: vec4<f32>, e: vec4<f32>, f: vec4<f32>,
    g: vec4<f32>, h: vec4<f32>, i: vec4<f32>,
    j: vec4<f32>, k: vec4<f32>, l: vec4<f32>, m: vec4<f32>,
    norm_scale: f32,
) -> vec4<f32> {
    let g0 = (j + k + l + m) * 0.25;
    let g1 = (a + b + d + e) * 0.25;
    let g2 = (b + c + e + f) * 0.25;
    let g3 = (d + e + g + h) * 0.25;
    let g4 = (e + f + h + i) * 0.25;
    let w0 = bl_karis_w(g0.rgb, norm_scale) * 0.5;
    let w1 = bl_karis_w(g1.rgb, norm_scale) * 0.125;
    let w2 = bl_karis_w(g2.rgb, norm_scale) * 0.125;
    let w3 = bl_karis_w(g3.rgb, norm_scale) * 0.125;
    let w4 = bl_karis_w(g4.rgb, norm_scale) * 0.125;
    return (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / max(w0 + w1 + w2 + w3 + w4, 1e-6);
}

fn bl_cam_down13_ana(uv: vec2<f32>, t: vec2<f32>, e_exp: f32, karis: bool) -> vec4<f32> {
    let a = bl_cam_tap_ana(uv + t * vec2<f32>(-2.0, -2.0), e_exp);
    let b = bl_cam_tap_ana(uv + t * vec2<f32>(0.0, -2.0), e_exp);
    let c = bl_cam_tap_ana(uv + t * vec2<f32>(2.0, -2.0), e_exp);
    let d = bl_cam_tap_ana(uv + t * vec2<f32>(-2.0, 0.0), e_exp);
    let e = bl_cam_tap_ana(uv, e_exp);
    let f = bl_cam_tap_ana(uv + t * vec2<f32>(2.0, 0.0), e_exp);
    let g = bl_cam_tap_ana(uv + t * vec2<f32>(-2.0, 2.0), e_exp);
    let h = bl_cam_tap_ana(uv + t * vec2<f32>(0.0, 2.0), e_exp);
    let i = bl_cam_tap_ana(uv + t * vec2<f32>(2.0, 2.0), e_exp);
    let j = bl_cam_tap_ana(uv + t * vec2<f32>(-1.0, -1.0), e_exp);
    let k = bl_cam_tap_ana(uv + t * vec2<f32>(1.0, -1.0), e_exp);
    let l = bl_cam_tap_ana(uv + t * vec2<f32>(-1.0, 1.0), e_exp);
    let m = bl_cam_tap_ana(uv + t * vec2<f32>(1.0, 1.0), e_exp);
    if (karis) {
        return bl_karis_combine_ana(a, b, c, d, e, f, g, h, i, j, k, l, m, e_exp / max(CAM_BLOOM_MIST, 1e-4));
    }
    return e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
}

/// (`--anamorphic-lens`) 1D horizontal exponential pre-convolution of the Level 0 emitter energy
/// in `bl_add.a` along the current scanline (`y` constant -> 100% cache-coherent) so the full-res
/// post pass can gather a silky, gap-free wide horizontal streak in 9 taps.
fn bl_ana_horiz_blur(uv: vec2<f32>, od: vec2<u32>) -> f32 {
    let px_u = (f32(od.y) / 540.0) / max(f32(od.x), 1.0);
    var acc = max(textureSampleLevel(bl_add, bl_lin, uv, 0.0).a, 0.0);
    let offs = array<f32, 5>(1.5, 3.5, 6.5, 10.5, 15.5);
    let wts = array<f32, 5>(0.7939, 0.5836, 0.3679, 0.1988, 0.0921);
    for (var k = 0; k < 5; k = k + 1) {
        let du = offs[k] * px_u;
        let ur = uv.x + du;
        let ul = uv.x - du;
        if (ur < 0.999) {
            acc = acc + max(textureSampleLevel(bl_add, bl_lin, vec2<f32>(ur, uv.y), 0.0).a, 0.0) * wts[k];
        }
        if (ul > 0.001) {
            acc = acc + max(textureSampleLevel(bl_add, bl_lin, vec2<f32>(ul, uv.y), 0.0).a, 0.0) * wts[k];
        }
    }
    return acc * 0.19713756;
}

/// The first level: the source frame's bright pass at half resolution.
@compute @workgroup_size(8, 8)
fn bloom_prefilter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let od = textureDimensions(bl_dst);
    if (gid.x >= od.x || gid.y >= od.y) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(od);
    let t = 1.0 / vec2<f32>(textureDimensions(bl_src));
    // (`--cine-camera`, compiled out without it) threshold-free: every pixel's share the
    // lens spreads at the adapted exposure (`bl_level.z * cam_state.gain`, 0 with the model off);
    // the levels' weights sum to 1 (cine_post.rs `CAM_BLOOM_WEIGHTS`).
    if (SF_CAMERA && bl_level.z > 0.0) {
        let e_exp = bl_level.z * bl_cam_gain();
        if (SF_ANAMORPHIC_LENS) {
            let out4 = bl_cam_down13_ana(uv, t, e_exp, SF_BLOOM_KARIS && bl_level.w > 0.5);
            textureStore(bl_dst, vec2<i32>(gid.xy), out4);
            return;
        }
        var out: vec3<f32>;
        if (SF_BLOOM_KARIS && bl_level.w > 0.5) {
            out = bl_karis_cam_down13(uv, t, e_exp);
        } else {
            out = bl_cam_down13(uv, t, e_exp);
        }
        textureStore(bl_dst, vec2<i32>(gid.xy), vec4<f32>(out, 1.0));
        return;
    }
    let th = skyu.bloom.x;
    var ana_a = 1.0;
    if (SF_ANAMORPHIC_LENS) {
        let raw0 = max(textureSampleLevel(bl_src, bl_lin, uv, 0.0).rgb, vec3<f32>(0.0));
        let clean0 = select(raw0, vec3<f32>(0.0), any(raw0 != raw0));
        ana_a = bl_ana_energy(clean0, 2.101 / max(th, 1e-4));
    }
    if (SF_BLOOM_KARIS && bl_level.w > 0.5) {
        textureStore(bl_dst, vec2<i32>(gid.xy), vec4<f32>(bl_karis_prefilter13(uv, t, th), ana_a));
        return;
    }
    var c = bl_down13(uv, t, true);
    // the glare from a source is capped at 16 x the threshold: the sun's disc
    // (thousands of times the sky) spread a ~300 px halo that buried its own edge and
    // lit what stood in front of it; the disc itself still clips in the frame.
    let cl = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    c = c * min(1.0, 16.0 * th / max(cl, 1e-6));
    let w = smoothstep(th, th + skyu.bloom.y * th, dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)));
    textureStore(bl_dst, vec2<i32>(gid.xy), vec4<f32>(c * w, ana_a));
}

@compute @workgroup_size(8, 8)
fn bloom_down(@builtin(global_invocation_id) gid: vec3<u32>) {
    let od = textureDimensions(bl_dst);
    if (gid.x >= od.x || gid.y >= od.y) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(od);
    let t = 1.0 / vec2<f32>(textureDimensions(bl_src));
    textureStore(bl_dst, vec2<i32>(gid.xy), vec4<f32>(bl_down13(uv, t, false), 1.0));
}

/// up_i = level_i x weight_i + tent(up_(i+1)); `bl_level.x` the weight.
@compute @workgroup_size(8, 8)
fn bloom_up(@builtin(global_invocation_id) gid: vec3<u32>) {
    let od = textureDimensions(bl_dst);
    if (gid.x >= od.x || gid.y >= od.y) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(od);
    let t = 1.0 / vec2<f32>(textureDimensions(bl_src));
    var s = bl_tap(uv, false) * 4.0;
    s = s + (bl_tap(uv + vec2<f32>(t.x, 0.0), false) + bl_tap(uv - vec2<f32>(t.x, 0.0), false) + bl_tap(uv + vec2<f32>(0.0, t.y), false) + bl_tap(uv - vec2<f32>(0.0, t.y), false)) * 2.0;
    s = s + bl_tap(uv + t, false) + bl_tap(uv - t, false) + bl_tap(uv + vec2<f32>(t.x, -t.y), false) + bl_tap(uv + vec2<f32>(-t.x, t.y), false);
    s = s / 16.0 * bl_level.y;
    let lv = textureSampleLevel(bl_add, bl_lin, uv, 0.0).rgb * bl_level.x;
    var out_a = 1.0;
    if (SF_ANAMORPHIC_LENS && f32(od.x) >= skyu.res.x * 0.45) {
        out_a = bl_ana_horiz_blur(uv, od);
    }
    textureStore(bl_dst, vec2<i32>(gid.xy), vec4<f32>(lv + s, out_a));
}
