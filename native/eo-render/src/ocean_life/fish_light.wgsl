// Scene-linear radiance before the water pass applies canopy shadow, wave
// focus and spectral extinction to the fish and its surroundings together.
fn fish_surface_light(albedo: vec3f, ambient: vec3f, key: vec3f, nl: f32, rv: f32,
                      footprint: f32, silver: bool, fin: bool, eye: bool) -> vec3f {
    // Inferred at the scale of a shoal: a silver flank reflects a larger
    // share into a lobe than a dark scale. As a fish recedes, broaden the
    // lobe while keeping its integral, so it cannot flash on a single pixel.
    let specular = select(select(0.015, 0.075, silver), 0.008, fin || eye);
    let sharpness = select(24.0, 96.0, eye);
    let power = sharpness / (1.0 + sharpness * footprint * footprint);
    let lobe = (power + 2.0) * 0.5 * pow(clamp(rv, 0.0, 1.0), power);
    // A fin transmits part of the diffuse energy from its reverse side.
    // The two sides share one budget and a backlit fish cannot reflect sun.
    let diffuse = clamp(albedo, vec3f(0.0), vec3f(1.0)) * (1.0 - specular);
    let front = max(0.0, nl);
    let cosine = mix(front, max(0.0, -nl), select(0.0, 0.35, fin));
    return (diffuse * (ambient + key * cosine) + key * (front * specular * lobe)) / 3.14159265;
}
