// Approximate a coated cylindrical lens's horizontal line spread in
// exposed scene-linear light. Distances are in pixels of a 1080-line
// frame. A bright source needs a narrow core and a wider, cooler skirt.
// Inferred lens response, independent of the world or material ID.
fn anamorphic_streak(delta: vec2f, reach: f32, source: vec3f, energy: f32) -> vec3f {
    let d = abs(delta);
    if (energy <= 0.0 || d.x >= reach || d.y >= 14.0) { return vec3f(0.0); }
    let u = d.x / max(reach, 1.0);
    let width = 0.82 + 0.92 * u;
    let a = d.y / width;
    // Keep the integral across the streak constant as it widens.
    let core = exp(-a * a) / width;
    let halo = exp(-0.075 * a * a) * (0.274 / width);
    let waist = 1.0 / (1.0 + 10.0 * u);
    let rolloff = (1.0 - smoothstep(0.52, 1.0, u)) * (1.0 - smoothstep(9.0, 14.0, d.y));
    let coating = mix(vec3f(0.87, 0.96, 1.0), vec3f(0.22, 0.60, 1.0), smoothstep(0.0, 0.28, u));
    return max(source, vec3f(0.0)) * coating * (energy * rolloff * waist * (core + 0.38 * halo));
}
