// The cache evaluates full-resolution pixel 2*q. At even/even pixels
// a direct fetch is exact. Elsewhere accept only samples consistent
// with the receiver's tangent plane and normal. View-depth differences
// alone grow on a receding road even when it is perfectly continuous.
fn rc_cache_support(delta: vec3f, footprint: vec3f, n: vec3f, nq: vec3f) -> f32 {
    let cosine = clamp(dot(n, nq), 0., 1.);
    // A long gap down a grazing ray can hide a step. Limit the plane error
    // to a quarter of the projected tap spacing plus 1 mm of roundoff.
    let offset = max(abs(dot(delta, n)), abs(dot(delta, nq)));
    if (offset * offset > dot(footprint, footprint) / 16. + 1e-6) { return 0.; }
    let c2 = cosine * cosine;
    let c4 = c2 * c2;
    return c4 * c4;
}

// Each probe describes a conditional irradiance and the fraction of
// the surface it represents. Interpolate their product, so a bright,
// untrusted probe cannot borrow another sample's confidence.
fn rc_reconstruct_cache(p: vec2i, rel: vec3f, n: vec3f, vd: f32) -> RcSample {
    let base = p / 2;
    let odd = p - base * 2;
    // The producer uses floor(full / 2), so a final odd column or row
    // has no matching tap. Resolve it directly even if both indices are even.
    let hd = vec2i(textureDimensions(rc_gi));
    if (any(base >= hd)) { return rc_value(vec4f(0.), 0.); }
    if (all(odd == vec2i(0))) {
        let z = textureLoad(rc_gi_z, base, 0).r;
        if (z > 0.) { return rc_value(textureLoad(rc_gi, base, 0), 1.); }
        return rc_value(vec4f(0.), 0.);
    }
    var energy = vec4f(0.);
    var support = 0.;
    let taps = (odd.x + 1) * (odd.y + 1);
    for (var k = 0; k < taps; k++) {
        let q = base + vec2i(k % (odd.x + 1), k / (odd.x + 1));
        if (any(q >= hd)) { continue; }
        let z = textureLoad(rc_gi_z, q, 0).r;
        if (z <= 0.) { continue; }
        let gnq = textureLoad(rc_gb_n, q * 2, 0);
        if (gnq.a < 0.25) { continue; }
        let nq = normalize(gnq.xyz * 2. - 1.);
        let point = rc_ray_rel(q, z);
        let footprint = point * (vd / z) - rel;
        let w = rc_cache_support(point - rel, footprint, n, nq);
        let s = textureLoad(rc_gi, q, 0);
        energy += vec4f(s.rgb, 1.) * (s.a * w);
        support += w;
    }
    // A minority of consistent neighbours cannot establish the surface.
    // The caller evaluates the original cache at this exact pixel instead.
    if (support <= 0.5 * f32(taps)) { return rc_value(vec4f(0.), 0.); }
    let result = vec4f(energy.rgb / max(energy.a, 1e-8), energy.a / support);
    return rc_value(result, 1.);
}
