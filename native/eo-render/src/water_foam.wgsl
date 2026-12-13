// water_fft already injects, advects and decays foam. Reconstruct an
// along-wind streak with a short, normalized one-sided filter. The two
// channels are the open ocean and sheltered water. On a periodic grid the
// sum of each channel is invariant, including for a single breaking texel.
fn wf_drift(crest: vec2f, recent: vec2f, older: vec2f) -> vec2f {
    return (4.0 * crest + 2.0 * recent + older) * (1.0 / 7.0);
}

// Rotated copies describe the same breaking area. In the distance favor
// their common signal to break up repetition without amplifying a crest.
// Crossfade before reducing to the geometric mean to keep both endpoints
// continuous when the wind field selects just one copy.
fn wf_coverage(a: f32, b: f32, blend: f32, aerial: f32) -> f32 {
    let geometric_mean = sqrt(max(a * b, 0.0));
    let overlap = 4.0 * blend * (1.0 - blend);
    return mix(mix(a, b, blend), geometric_mean, aerial * overlap);
}

// Use the same visible albedo range as the non-atlas path in water.wgsl
// (Whitlock et al. and Frouin et al.). Color comes from the incident light.
fn wf_albedo(thickness: f32) -> f32 {
    return mix(0.40, 0.58, smoothstep(0.06, 0.68, thickness));
}
