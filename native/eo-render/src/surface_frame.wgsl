fn uv_tangent(n: vec3f, du: vec3f) -> vec3f {
    let u = du - n * dot(n, du);
    let u2 = dot(u, u);
    if (!(u2 > 1e-10 * dot(du, du))) { return vec3f(0.); }
    return u * inverseSqrt(u2);
}

// Texture-space normal maps use equal-length tangent axes, even when an
// island was scaled or sheared. Preserve the orientation of the authored
// island independently of the screen winding. Maps here have V down.
fn uv_relief(n: vec3f, px: vec3f, py: vec3f, dx: vec2f, dy: vec2f,
             bump: vec3f, gain: f32) -> vec3f {
    let det = dx.x * dy.y - dx.y * dy.x;
    // Test the angle of the two gradients, not their units per pixel.
    let extent = dot(dx, dx) * dot(dy, dy);
    if (!(det * det > 1e-12 * extent)) { return n; }
    let du = (px * dy.y - py * dx.y) * sign(det);
    let dv = (py * dx.x - px * dy.x) * sign(det);
    let t = uv_tangent(n, du);
    let b = cross(n, t);
    let orient = dot(b, dv);
    if (!(orient * orient > 1e-10 * dot(dv, dv))) { return n; }
    let delta = t * bump.x - b * (sign(orient) * bump.y);
    return normalize(n * max(bump.z, 0.05) + delta * gain);
}
