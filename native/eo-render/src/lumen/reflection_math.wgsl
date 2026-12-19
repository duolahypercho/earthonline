// Copyright Epic Games, Inc. All Rights Reserved.
// Modified Code under the Unreal Engine EULA (LICENSE.txt).
// Ported from Unreal Engine 5.9.0, 3eff67728f3af055923319b71972e86b39cc77bd.
// See ../../LICENSE.md for the upstream paths, adaptations and scope.

// LumenReflections.usf 284-390, MonteCarlo.ush 390-475. Isotropic opaque
// specialization of the bounded VNDF. Earth supplies a reproducible pair
// of random numbers and the surface basis. The stored reciprocal is the
// micro-normal density used by the upstream resolve, before conversion to
// the reflected direction measure by dividing the PDF by 4 * dot(V, H).
const LR_PI = 3.141592653589793;
const LR_MIN_CONE = 0.00001;
const LR_MIRROR = 0.001;

fn lr_cap_k(v: vec3f, alpha2: f32) -> f32 {
    let s = 1. + length(v.xy);
    let s2 = s * s;
    return s2 * (1. - alpha2) / (s2 + alpha2 * v.z * v.z);
}

fn lr_visible_ggx(v: vec3f, alpha: f32, sample_uv: vec2f, bounded: bool) -> vec4f {
    let alpha2 = alpha * alpha;
    let k = select(1., lr_cap_k(v, alpha2), bounded);
    let stretched = vec3f(alpha * v.xy, v.z);
    let vh = normalize(stretched);
    let z = mix(1., -k * vh.z, sample_uv.y);
    let r = sqrt(clamp(1. - z * z, 0., 1.));
    let phi = 2. * LR_PI * sample_uv.x;
    let h0 = vec3f(r * cos(phi), r * sin(phi), z) + vh;
    let h = normalize(vec3f(alpha * h0.xy, max(h0.z, 0.)));
    // Keep xy rather than subtracting two nearly equal values for mirrors.
    let q = dot(h.xy, h.xy) + alpha2 * h.z * h.z;
    let d = alpha2 / (LR_PI * q * q);
    let pdf_h = 2. * d * max(dot(v, h), 0.) / (k * v.z + length(stretched));
    return vec4f(h, pdf_h);
}

fn lr_direction(v: vec3f, n: vec3f, t: vec3f, b: vec3f, roughness: f32, xi: vec2f) -> vec4f {
    if (roughness < LR_MIRROR) {
        return vec4f(reflect(-v, n), LR_MIN_CONE);
    }
    let tangent_v = vec3f(dot(v, t), dot(v, b), max(dot(v, n), 0.));
    // Upstream GGXSamplingBias = 0.1. PDF deliberately stays the same as
    // in ImportanceSampleVisibleGGX, even under this sampling bias.
    let h = lr_visible_ggx(tangent_v, roughness * roughness, vec2f(xi.x, xi.y * 0.9), true);
    let direction = reflect(-v, normalize(h.x * t + h.y * b + h.z * n));
    return vec4f(direction, max(LR_MIN_CONE, 1. / max(h.w, 0.0001)));
}

// MonteCarlo.ush 66-71, 118-136.
fn lr_disk(i: u32, count: u32, seed: vec2u) -> vec2f {
    let e = vec2f(fract(f32(i) / f32(count) + f32(seed.x) / 65536.),
        f32((reverseBits(i) >> 16u) ^ seed.y) / 65536.);
    let p = 2. * e - 0.99999994;
    let a = abs(p);
    let radius = max(a.x, a.y);
    let phi = (LR_PI / 4.) * (min(a.x, a.y) / (radius + 5.42101086243e-20) + select(0., 2., a.y >= a.x));
    let xy = abs(vec2f(cos(phi), sin(phi))) * radius;
    return select(xy, -xy, p < vec2f(0.));
}

// Common.ush 449-465, LumenReflectionDenoiserCommon.ush 15-41.
// Earth stores scene radiance. Perform the range compression at the same
// pre-exposure as the trace and invert it before passing on radiance.
fn lr_luma(rgb: vec3f) -> f32 {
    return dot(rgb, vec3f(0.2126390059, 0.7151686788, 0.0721923154));
}

fn lr_limit_ray(rgb: vec3f, exposure: f32) -> vec3f {
    let peak = max(rgb.r, max(rgb.g, rgb.b)) * exposure;
    return rgb * (40. / max(40., peak));
}

fn lr_encode(rgb: vec3f, exposure: f32) -> vec3f {
    return rgb / (1. + lr_luma(rgb) * exposure * 0.1);
}

fn lr_decode(rgb: vec3f, exposure: f32) -> vec3f {
    return rgb / max(1. - lr_luma(rgb) * exposure * 0.1, 1e-6);
}

// LumenReflectionResolve.usf 58-74, 467-476, 529-577. A sample carries
// inverse PDF; use the direction to the contact, not the emitting texel's
// outgoing direction. Centre contact distance bounds every neighbor.
fn lr_weight(v: vec3f, n: vec3f, a2: f32, direction: vec3f, inverse_pdf: f32) -> f32 {
    let sum_vl = v + direction;
    if (dot(sum_vl, sum_vl) <= 1e-12 || inverse_pdf <= 0.) { return 0.; }
    let nh = clamp(dot(n, normalize(sum_vl)), -1., 1.);
    let q = (nh * a2 - nh) * nh + 1.;
    return a2 * inverse_pdf / (LR_PI * q * q);
}

fn lr_valid_tap(pixel: vec2f, extent: vec2u, inverse_pdf: f32, depth: f32) -> bool {
    return all(pixel >= vec2f(0.)) && all(pixel < vec2f(extent)) && inverse_pdf > 0. && depth > 0.;
}

fn lr_to_neighbor(origin_delta: vec3f, sample_ray: vec3f, distance_m: f32, center_m: f32) -> vec3f {
    let end = origin_delta + sample_ray * min(distance_m, center_m);
    if (dot(end,end) > 0.) { return normalize(end); }
    return sample_ray;
}

fn lr_resolved(sum: vec4f, fallback: vec3f, exposure: f32) -> vec3f {
    if (sum.w <= 1e-6) { return fallback; }
    return lr_decode(sum.rgb / sum.w, exposure);
}
