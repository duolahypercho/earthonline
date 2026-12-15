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

// The pixel's horizontal ray and the span across and along it in metres.
// At grazing incidence a pixel can be metres long but centimetres wide.
// Measuring across the camera axis instead overcounts glints off centre.
fn wc_footprint(ray: vec2f, dx: vec2f, dy: vec2f) -> vec4f {
    let along = normalize(select(vec2f(1.0, 0.0), ray, dot(ray, ray) > 1e-8));
    let across = vec2f(-along.y, along.x);
    let width = max(abs(dot(dx, across)), abs(dot(dy, across)));
    let depth = max(abs(dot(dx, along)), abs(dot(dy, along)));
    return vec4f(along, clamp(width, 1e-5, 64.0), clamp(depth, 1e-5, 4096.0));
}
