// Share one normalization between the meter and the diffuse underwater field.
fn uw_surface_fraction(window_zenith: vec3f, open_ed: vec3f, zenith: vec3f) -> vec3f {
    return clamp(window_zenith / max(open_ed * zenith, vec3f(1e-6)), vec3f(0.0), vec3f(1.0));
}

fn uw_diffuse_fraction(surface_share: vec3f, reduced_scatter: vec3f, depth: f32) -> vec3f {
    return mix(vec3f(1.0), surface_share, exp(-reduced_scatter * depth));
}

// Centre-weighted log mean. Preserve night and deep-water contrast by
// limiting gain to five stops and correcting only half the cast in log space.
fn uw_irradiance_meter(readings: vec3f, light: vec3f) -> vec3f {
    let meter = exp(dot(vec3f(0.25, 0.5, 0.25), log(max(readings, vec3f(1e-6)))));
    let gain = clamp(pow((0.12 / 3.14159265) / meter, 0.85), 1.0, 32.0);
    let level = dot(light, vec3f(0.2126, 0.7152, 0.0722));
    let balance = clamp(sqrt(level / max(light, vec3f(1e-5))), vec3f(0.6), vec3f(2.0));
    return gain * balance;
}


// At a split waterline the wet part of the near plane sees the submerged
// frame. Once the eye enters the water, even an upward ray can hit the
// underside before that plane. Retire the air frame over one near distance.
fn uw_port_coverage(eye_depth: f32, near_m: f32, wet_edge: f32) -> f32 {
    let immersed = smoothstep(0.0, max(near_m, 1e-5), eye_depth);
    return mix(wet_edge, 1.0, immersed);
}
