// Compact standalone cache only. The composite subtracts this term from
// the HDR frame before adding traced diffuse. Tiny absolute errors here
// can exceed the reflection or direct light that should survive the swap.
// sf:CACHE_PRECISION+
// Encode each channel independently in scene units. An exponent chosen
// by a bright red channel can erase the green and blue of an open shadow.
// In log2(1 + 4096*x), six octaves at 96 codes/octave protect small
// returns below 63/4096. The remaining 447 codes span 22 octaves up to
// the half-float ceiling. Both pieces meet at code 576 and zero is exact.
fn rc_diffuse_code(rgb: vec3f) -> vec3f {
    let u = log2(vec3f(1.) + 4096. * clamp(rgb, vec3f(0.), vec3f(65504.)));
    return round(min(96. * u, vec3f(576.) + (u - vec3f(6.)) * (447. / 22.)));
}

fn rc_encode_diffuse(rgb: vec3f, gain: f32) -> vec4f {
    return vec4f(rc_diffuse_code(rgb) / 1023., 1.);
}

fn rc_decode_diffuse(a: vec4f, gain: f32) -> vec3f {
    let q = round(a.rgb * 1023.);
    let u = max(q / 96., vec3f(6.) + (q - vec3f(576.)) * (22. / 447.));
    let decoded = (exp2(u) - vec3f(1.)) / 4096.;
    return quantizeToF16(min(decoded, vec3f(65504.)));
}

// Store the exact same representable diffuse term that will be subtracted.
// Otherwise a change of range can erase a smaller, unrelated reflection
// even when the new indirect light is genuinely zero.
fn rc_preserve_residual(color: vec4f, old: vec3f, a: vec4f, gain: f32) -> vec4f {
    return vec4f((color.rgb - old) + rc_decode_diffuse(a, gain), color.a);
}
// sf:CACHE_PRECISION-
fn rc_preserve_residual(color: vec4f, old: vec3f, a: vec4f, gain: f32) -> vec4f {
    return color;
}
struct RcDiffuseExport { a: vec4f }
fn rc_encode_diffuse(rgb: vec3f, gain: f32) -> vec4f {
    let rc_a_e = max(rgb, vec3f(0.)) * max(gain, 1e-3);
    var out: RcDiffuseExport;
    out.a = vec4<f32>(rc_a_e / (rc_a_e + vec3<f32>(1.0)), 1.0);
    return out.a;
}

fn rc_decode_diffuse(a: vec4f, gain: f32) -> vec3f {
    let ga_p = clamp(a.rgb, vec3<f32>(0.0), vec3<f32>(0.999));
    return (ga_p / (vec3<f32>(1.0) - ga_p)) / max(gain, 1e-3);
}
// sf:end
