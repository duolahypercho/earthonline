// Optical depth per sun-facing slab from strand_dom_accum_fs. Each
// column holds four constant-density cells in the groom's light space.
// Only integrate between the probe and its first accepted hit.
struct LpGroom {
    light_vp: mat4x4f,
    params: vec4f,
    bounds: vec4f,
}
@group(1) @binding(8) var lp_groom_front: texture_depth_2d;
@group(1) @binding(9) var lp_groom_slabs: texture_2d<f32>;
@group(1) @binding(10) var<uniform> lp_groom: LpGroom;

fn lp_hair_tau(slabs: vec4f, z: f32, dz: f32, length_m: f32) -> f32 {
    let start = vec4f(0., .045, .11, .22);
    let end = vec4f(.045, .11, .22, .44);
    let density = slabs / (end - start);
    if (abs(dz) < 1e-7) {
        let inside = (vec4f(z) >= start) & (vec4f(z) < end);
        return dot(density, select(vec4f(0.), vec4f(length_m), inside));
    }
    let a = (start - z) / dz;
    let b = (end - z) / dz;
    let overlap = min(max(a, b), vec4f(length_m)) - max(min(a, b), vec4f(0.));
    return dot(density, max(overlap, vec4f(0.)));
}

fn lp_hair_transmission(origin: vec3f, dir: vec3f, limit: f32) -> f32 {
    if (lp_groom.params.z < .5 || limit <= 0.) { return 1.; }
    let p = (lp_groom.light_vp * vec4f(origin, 1.)).xyz;
    let v = (lp_groom.light_vp * vec4f(dir, 0.)).xyz;
    let uvz = vec3f(.5 + .5 * p.x, .5 - .5 * p.y, p.z);
    let step_uvz = vec3f(.5 * v.x, -.5 * v.y, v.z);
    let parallel = abs(step_uvz) < vec3f(1e-9);
    if (any(parallel & ((uvz < vec3f(0.)) | (uvz >= vec3f(1.))))) { return 1.; }
    let inverse = vec3f(1.) / select(step_uvz, vec3f(1.), parallel);
    let a = -uvz * inverse;
    let b = (vec3f(1.) - uvz) * inverse;
    let near = select(min(a, b), vec3f(0.), parallel);
    let far = select(max(a, b), vec3f(limit), parallel);
    var t = max(0., max(max(near.x, near.y), near.z));
    let end = min(limit, min(min(far.x, far.y), far.z));
    if (t >= end) { return 1.; }

    let dims = vec2i(textureDimensions(lp_groom_front));
    let grid = vec2f(dims);
    let pixel = uvz.xy * grid;
    let velocity = step_uvz.xy * grid;
    let stride = select(vec2i(-1), vec2i(1), velocity > vec2f(0.));
    var cell = clamp(vec2i(floor(pixel + t * velocity)), vec2i(0), dims - vec2i(1));
    let edge = vec2f(cell + max(stride, vec2i(0)));
    var crossing = select((edge - pixel) * inverse.xy / grid, vec2f(end), parallel.xy);
    let span = abs(inverse.xy) / grid;
    var tau = 0.;
    // A straight line crosses at most width + height cell boundaries.
    for (var i = 0; i < dims.x + dims.y; i++) {
        if (any(cell < vec2i(0)) || any(cell >= dims)) { break; }
        let next = min(end, min(crossing.x, crossing.y));
        let front = textureLoad(lp_groom_front, cell, 0);
        if (front < .9999 && next > t) {
            let z = (uvz.z + t * step_uvz.z - front) * lp_groom.params.x;
            let slabs = textureLoad(lp_groom_slabs, cell, 0);
            tau += lp_hair_tau(slabs, z, step_uvz.z * lp_groom.params.x, next - t);
        }
        if (next >= end) { break; }
        let crossed = crossing <= vec2f(next);
        cell += select(vec2i(0), stride, crossed);
        crossing += select(vec2f(0.), span, crossed);
        t = max(t, next);
    }
    return clamp(exp(-tau * lp_groom.params.y), .16, 1.);
}
