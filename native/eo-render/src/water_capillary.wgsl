// The two rotated reads scale the same final cascade into different
// capillary bands. The lower cutoff comes from eo_water::waves::CUT_M.
// Keep a band above four pixels per period and retire it by Nyquist.
// xy is the resolved amplitude of each read, z is their omitted power.
const WC_RATE = vec2f(7.3, 3.1);
const WC_GAIN = vec2f(0.55, 0.35);

fn wc_bands(pixel_m: f32, shortest_m: f32) -> vec3f {
    let span = WC_RATE * (pixel_m / shortest_m);
    let keep = vec2f(1.0) - smoothstep(vec2f(0.25), vec2f(0.5), span);
    let omit = dot(WC_GAIN * WC_GAIN, vec2f(1.0) - keep * keep);
    return vec3f(keep, omit);
}
