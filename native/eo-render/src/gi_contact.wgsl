
// Private accumulators for one invocation of the GI receiver, before
// temporal accumulation. Preserve the gather's radiance, cosine weights
// and sky semantics, including the untraced-cell sentinel.
var<private> gc_bins: vec4f;
var<private> gc_weight: f32;
fn gc_read(value: vec4f, weight: f32) -> vec4f {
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

fn gc_tap(p: vec2i, c: vec3f, n: vec3f) -> f32 {
    if (any(p < vec2i(0)) || any(p >= vec2i(rt.size.zw))) { return 0.; }
    let other = rt_pos(p);
    if (other.w <= 0. || textureLoad(rt_gb_n, p, 0).a < .25) { return 0.; }
    return gc_height(other.xyz - c, n);
}

fn gc_contact(pixel: vec2i, c: vec3f, n: vec3f, covered: f32) -> f32 {
    // Four axes in the tangent neighbourhood, two horizons per axis.
    // A flat or already represented patch needs only the coarse taps.
    let axes = array<vec2i, 4>(vec2i(1,0), vec2i(0,1), vec2i(1,1), vec2i(1,-1));
    var horizon = vec4f(0.);
    var opposite = vec4f(0.);
    for (var i = 0u; i < 4u; i++) {
        let delta = axes[i] * 4;
        horizon[i] = gc_tap(pixel + delta, c, n);
        opposite[i] = gc_tap(pixel - delta, c, n);
    }
    let coarse = dot(horizon + opposite, vec4f(.125));
    let refine = smoothstep(0., .0625, coarse - covered);
    if (refine <= 0.) { return coarse; }
    // Only directions that encountered a plausible blocker need finer
    // depth sampling. Never sum multiple samples of the same horizon.
    for (var i = 0u; i < 4u; i++) {
        let delta = axes[i];
        if (horizon[i] > 0.) {
            let detail = max(gc_tap(pixel + delta, c, n), gc_tap(pixel + delta * 8, c, n));
            horizon[i] = mix(horizon[i], max(horizon[i], detail), smoothstep(0., .25, horizon[i]));
        }
        if (opposite[i] > 0.) {
            let detail = max(gc_tap(pixel - delta, c, n), gc_tap(pixel - delta * 8, c, n));
            opposite[i] = mix(opposite[i], max(opposite[i], detail), smoothstep(0., .25, opposite[i]));
        }
    }
    return mix(coarse, dot(horizon + opposite, vec4f(.125)), refine);
}
