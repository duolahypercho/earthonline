
// Private accumulators for one invocation of the GI receiver, before
// temporal accumulation. Preserve the gather's radiance, cosine weights
// and sky semantics, including the untraced-cell sentinel.
var<private> gc_bins: vec4f;
var<private> gc_weight: f32;
fn gc_decode(value: vec4f, weight: f32) -> vec4f {
    let info = gc_unpack(value.a);
    if (info.x >= 0.) {
        gc_bins += vec4f(value.rgb, 1.) * (info.y * weight);
        gc_weight += weight;
    }
    return vec4f(value.rgb, info.x);
}

// A sample estimates the cosine-weighted fraction below the local
// horizon, sin²(elevation). Reject points below the tangent plane,
// other depth layers beyond reach, and positions outside the viewport.
fn gc_height(delta: vec3f, n: vec3f) -> f32 {
    let d2 = dot(delta, delta);
    let h = max(0., dot(delta, n) - .001);
    return saturate(h * h / max(d2, 1e-8)) * gc_near(-sqrt(d2));
}

// Keep the first moment of incoming light and the same quadrature with
// constant radiance. Their difference is zero for a uniform sky, including
// jittered classes and receivers with a missing direction.
var<private> gc_light: vec4f;
var<private> gc_basis: vec3f;
// Probe sharing substitutes the texel load at this entry point.
fn gc_read(value: vec4f, weight: f32, d: vec3f) -> vec4f {
    let sample = gc_decode(value, weight);
    if (sample.w >= 0.) {
        let energy = dot(sample.rgb,vec3f(.2126,.7152,.0722)) * weight;
        gc_light += vec4f(d,1.) * energy;
        gc_basis += d * weight;
    }
    return sample;
}

// First moment of a cosine-weighted hemisphere above one horizon.
// With h = sin^2(elevation), the tangent integral below it is proportional
// to 1 - (1 - h)^(3/2), and the remaining vertical part to 1 - h^(3/2).
fn gc_visible(tap: vec4f, h: f32) -> vec3f {
    let clear = 1. - h;
    return -tap.xyz * (1. - clear * sqrt(clear));
}
fn gc_bent(n: vec3f, tangent: vec3f, vertical: f32) -> vec3f {
    let moment = tangent + n * max(vertical,0.);
    return select(n, moment * inverseSqrt(max(dot(moment,moment),1e-8)), dot(moment,moment) > 1e-8);
}
fn gc_replace(residual: f32, bent: vec3f, n: vec3f) -> f32 {
    if (gc_light.w <= 0. || gc_weight <= 0.) {return residual;}
    let incoming = gc_light.xyz / gc_light.w - gc_basis / gc_weight;
    let alignment = clamp(dot(incoming,bent-n*dot(n,bent)),-1.,1.);
    // Adjust only the unresolved solid angle. Never apply another AO term.
    return residual - alignment * min(residual, 1.-residual);
}

fn gc_tap(p: vec2i, c: vec3f, n: vec3f) -> vec4f {
    if (any(p < vec2i(0)) || any(p >= vec2i(rt.size.zw))) { return vec4f(0.); }
    let other = rt_pos(p);
    if (other.w <= 0. || textureLoad(rt_gb_n, p, 0).a < .25) { return vec4f(0.); }
    let delta = other.xyz - c;
    let tangent = delta - n * dot(delta,n);
    return vec4f(tangent * inverseSqrt(max(dot(tangent,tangent),1e-8)), gc_height(delta,n));
}

fn gc_contact(pixel: vec2i, c: vec3f, n: vec3f, covered: f32) -> vec4f {
    // Four axes in the tangent neighbourhood, two horizons per axis.
    // A flat or already represented patch needs only the coarse taps.
    let axes = array<vec2i, 4>(vec2i(1,0), vec2i(0,1), vec2i(1,1), vec2i(1,-1));
    var samples: array<vec4f,8>;
    var coarse = 0.;
    for (var i = 0u; i < 4u; i++) {
        let delta = axes[i] * 4;
        samples[2u*i] = gc_tap(pixel + delta, c, n);
        samples[2u*i + 1u] = gc_tap(pixel - delta, c, n);
        coarse += .125 * (samples[2u*i].w + samples[2u*i + 1u].w);
    }
    let refine = smoothstep(0., .0625, coarse - covered);
    if (refine <= 0.) { return vec4f(n,coarse); }
    var tangent = vec3f(0.);
    var vertical = 1.;
    var local = 0.;
    for (var i = 0u; i < 8u; i++) {
        let tap = samples[i];
        if (tap.w <= 0.) {continue;}
        let delta = axes[i/2u] * select(1,-1,(i&1u) != 0u);
        let detail = max(gc_tap(pixel + delta,c,n).w, gc_tap(pixel + delta*8,c,n).w);
        let h = mix(tap.w,max(tap.w,detail),refine*smoothstep(0.,.25,tap.w));
        local += .125 * h;
        tangent += .125 * gc_visible(tap,h);
        vertical -= .125 * h * sqrt(h);
    }
    return vec4f(gc_bent(n,tangent,vertical),local);
}
