
// Per-fragment relief. The mesh is the top of the height field. A height
// of one is on that plane. The ray and all final taps use the same chart.
struct PomRay {
    delta: vec2f,
    weight: f32,
    steps: i32,
}
struct PomHit {
    uv: vec2f,
    depth: f32,
}
var<private> pom_sun_visibility: f32 = 1.;

// Solve for screen displacement in pixels using the original gradients.
// This also covers non-square repeats, a turned chart and mirrored UV0.
fn pom_ray(delta: vec2f, dx: vec2f, dy: vec2f, nv: f32) -> PomRay {
    let det = dx.x * dy.y - dx.y * dy.x;
    if (!(nv > .12 && det * det > 1e-10 * dot(dx,dx) * dot(dy,dy))) {
        return PomRay();
    }
    let px = length(vec2f(delta.x * dy.y - delta.y * dy.x, delta.y * dx.x - delta.x * dx.y) / det);
    // A subpixel ray needs no reads. Fade before the tangent horizon,
    // where a shallow height field can no longer describe the silhouette.
    let w = smoothstep(.65, 1.75, px) * smoothstep(.12, .36, nv);
    if (!(w > 0.)) { return PomRay(); }
    return PomRay(delta * w, w, i32(clamp(ceil(px * .65), 2., 8.)));
}

// Project a tangent displacement in metres back through the surface's
// world-space derivatives. Preserve the UV scale instead of normalizing it.
fn pom_project(p: vec3f, px: vec3f, py: vec3f, dx: vec2f, dy: vec2f) -> vec2f {
    let axis = cross(px, py);
    let d = dot(axis, axis);
    if (!(d > 1e-10 * dot(px,px) * dot(py,py))) { return vec2f(0.); }
    return (dx * dot(cross(p, py), axis) + dy * dot(cross(px, p), axis)) / d;
}

fn pom_read(tex: texture_2d_array<f32>, smp: sampler, layer: i32, uv: vec2f,
            dx: vec2f, dy: vec2f, channel: u32) -> f32 {
    // VT_HEIGHT_SAMPLE
    return textureSampleGrad(tex, smp, uv, layer, dx, dy)[channel];
}

fn pom_height(tex: texture_2d_array<f32>, smp: sampler, layer: i32, uv: vec2f,
              dx: vec2f, dy: vec2f, channel: u32, span: vec2f, fill: f32) -> f32 {
    let raw = pom_read(tex, smp, layer, uv, dx, dy, channel);
    return max(fill, clamp((raw - span.x) / max(span.y - span.x, .02), 0., 1.));
}

// Stop at the first crossing and linearly interpolate between adjacent
// samples. The optional fill keeps a joint's sand above the scanned bed.
fn pom_trace(tex: texture_2d_array<f32>, smp: sampler, layer: i32, uv: vec2f,
             dx: vec2f, dy: vec2f, ray: PomRay, channel: u32, span: vec2f, fill: f32) -> PomHit {
    if (ray.steps == 0) { return PomHit(uv, 0.); }
    let step = 1. / f32(ray.steps);
    var last = 0.;
    for (var i = 0; i <= ray.steps; i++) {
        let d = f32(i) * step;
        let h = pom_height(tex, smp, layer, uv + ray.delta * d, dx, dy, channel, span, fill);
        let above = (1. - h) - d;
        if (above <= 0.) {
            let t = max(0., d + step * above / max(last - above, 1e-6));
            return PomHit(uv + t * ray.delta, t);
        }
        last = above;
    }
    return PomHit(uv + ray.delta, 1.);
}

// One midpoint test along the outgoing ray. Only the direct key light is
// attenuated. A missing ray, a flat scan or an unlit face costs no tap.
fn pom_shadow(tex: texture_2d_array<f32>, smp: sampler, layer: i32, hit: PomHit,
              dx: vec2f, dy: vec2f, channel: u32, sun_delta: vec2f, nl: f32, w: f32) {
    if (hit.depth > .04 && nl > .06 && w > .01) {
        let climb = hit.depth * .5;
        let h = pom_read(tex, smp, layer, hit.uv + sun_delta * climb, dx, dy, channel);
        let occ = clamp((h + climb - 1.) * 2.7, 0., 1.);
        pom_sun_visibility = min(pom_sun_visibility, 1. - occ * w * smoothstep(.06, .24, nl));
    }
}

// UV0 and projected scans. For bounded maps fade to the original chart at
// its border so a displaced lookup cannot wrap onto the opposite edge.
fn pom_surface(tex: texture_2d_array<f32>, smp: sampler, layer: i32, channel: u32,
               uv: vec2f, dx: vec2f, dy: vec2f, px: vec3f, py: vec3f, to_eye: vec3f,
               sun: vec3f, metres: f32, bounded: bool) -> vec2f {
    if (!(metres > 0.) || layer < 0) { return uv; }
    let n0 = cross(px, py);
    let sq = dot(n0, n0);
    if (!(sq > 1e-10 * dot(px,px) * dot(py,py))) { return uv; }
    let n = n0 * (sign(dot(n0, to_eye)) * inverseSqrt(sq));
    let v = to_eye * inverseSqrt(max(dot(to_eye,to_eye), 1e-12));
    let nv = dot(n, v);
    if (nv <= .12) { return uv; }
    let delta = pom_project(-v, px, py, dx, dy) * (metres / nv);
    var ray = pom_ray(delta, dx, dy, nv);
    if (ray.steps == 0) { return uv; }
    if (bounded) {
        let room = min(uv, 1. - uv) / max(abs(ray.delta) + abs(dx) + abs(dy), vec2f(1e-7));
        let fade = smoothstep(0., 1., min(room.x, room.y));
        if (fade <= 0.) { return uv; }
        ray.delta *= fade;
        ray.weight *= fade;
    }
    let hit = pom_trace(tex, smp, layer, uv, dx, dy, ray, channel, vec2f(0.,1.), 0.);
    let nl = dot(n, sun);
    if (nl > .06 && hit.depth > .04) {
        let ds = pom_project(sun, px, py, dx, dy) * (metres * ray.weight / max(nl, .28));
        let q = hit.uv + ds * (hit.depth * .5);
        if (!bounded || all(q == clamp(q, vec2f(0.), vec2f(1.)))) {
            pom_shadow(tex, smp, layer, hit, dx, dy, channel, ds, nl, ray.weight);
        }
    }
    return hit.uv;
}
