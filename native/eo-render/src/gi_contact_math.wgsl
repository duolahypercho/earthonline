
// World-space support of the fine end of the probe filter. One receiver
// only refines sub-grid structure. Broad shadows stay in the original GI.
const GC_RANGE: f32 = .20;
fn gc_near(alpha: f32) -> f32 {
    // Raw probe alpha is -hit distance in metres, or a nonnegative sky
    // share. The untraced sentinel is farther than any contact.
    if (alpha >= 0.) { return 0.; }
    return 1. - smoothstep(.5 * GC_RANGE, GC_RANGE, -alpha);
}

// Filtered RGBA16F alpha normally holds [0,1] sky or -1 for an empty bin.
// Keep both special cases. For a mixed sky/contact bin conservatively
// count all non-sky weight as covered. It must not receive a second shadow.
fn gc_pack(sky: f32, close: f32) -> f32 {
    if (close <= 0. || sky < 0.) { return sky; }
    return select(2. + saturate(close), 4. + sky, sky > 0.);
}

// With no usable neighbours the filter keeps the original light, even
// below the probe's tangent. A differently oriented receiver can still
// use that bin, so preserve the hit fraction paired with that light.
fn gc_filtered_alpha(sky: f32, own: f32, contact: f32, total: f32) -> f32 {
    if (total > 1e-3) { return gc_pack(sky, contact / total); }
    return gc_pack(sky, gc_near(own));
}

fn gc_unpack(a: f32) -> vec2f {
    if (a >= 4.) { return vec2f(a - 4., 5. - a); }
    if (a >= 2.) { return vec2f(0., a - 2.); }
    return vec2f(a, 0.);
}

fn gc_residual(local: f32, covered: f32) -> f32 {
    // Only replace the angular share missing from this receiver. A
    // completely occluded bin has no distant light left to replace.
    return saturate((local - covered) / max(1. - covered, 1e-5));
}

fn gc_return(before: vec3f, bins: vec4f, weight: f32) -> vec3f {
    // Prefer the light the probes actually found on nearby surfaces.
    // With less than one cosine-weighted direction of evidence, fall
    // back continuously to the existing diffuse return approximation.
    let measured = bins.rgb * (3.14159265 / max(bins.w, 1e-6));
    let confidence = smoothstep(0., weight / 16., bins.w);
    return mix(before * GC_BOUNCE, min(measured, before), confidence);
}
