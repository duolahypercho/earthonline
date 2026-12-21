// Earth adapter for the uniform probe grid. Neighboring camera depths
// can agree on opposite sides of a partition. Require visibility between
// the actual biased ray origins for every nonzero donor, or use the
// existing per-receiver gather. Never discard and reweight a subset.
@group(2) @binding(13) var lp_support_out: texture_storage_2d<rg32float, write>;
@group(2) @binding(14) var lp_support_in: texture_2d<f32>;
@group(2) @binding(18) var lp_support_prev: texture_2d<f32>;

fn lp_save(stencil: LpStencil, hp: vec2i, owners: u32) {
    let v = select(vec4u(0u), vec4u(1u, 2u, 4u, 8u), stencil.weights > vec4f(0.));
    let bits = v.x + v.y + v.z + v.w;
    let key = select(0., lp_pack(stencil.tile[0], bits, rt.size.zw), stencil.reason <= 2u);
    textureStore(lp_support_out, hp, vec4f(key, f32(owners), 0., 0.));
}

// lp:ray-start
// Reconstruct a prior texel-center ray from the previous jittered camera.
// A singular or otherwise unusable projection cannot validate a segment.
fn lp_history_ray(prior_pixel: vec2u, size: vec2u, depth: f32) -> vec3f {
    let ndc = (vec2f(prior_pixel) + .5) / vec2f(size) * vec2f(2., -2.) + vec2f(-1., 1.);
    let ax = vec3f(rt.prev_vp[0].x, rt.prev_vp[1].x, rt.prev_vp[2].x);
    let ay = vec3f(rt.prev_vp[0].y, rt.prev_vp[1].y, rt.prev_vp[2].y);
    let aw = vec3f(rt.prev_vp[0].w, rt.prev_vp[1].w, rt.prev_vp[2].w);
    let line = cross(ax - ndc.x * aw, ay - ndc.y * aw);
    let scale = dot(line, aw);
    if (!(abs(scale) > 0.)) { return vec3f(0.); }
    return line * (depth / scale);
}

// lp:ray-end
fn lp_origin(c: vec3f, n: vec3f, vd: f32) -> vec3f {
// lp:earth-bias
    return o;
}


// Validate the exact set of full-resolution pixels assigned to this
// half-resolution receiver. Floor-sized buffers put the odd last column
// and row in the final footprint, which can therefore cover up to 3x3.
// Bit zero represents the center itself. A refused neighbor retains its
// own forward result and never borrows a different half-rate sample.
fn lp_owners(hp: vec2i, pixel: vec2i, c: vec3f, n: vec3f, depth: f32) -> u32 {
    let start = lp_origin(c, n, depth);
    if (!(all(abs(start) <= vec3f(3.4028234e38)) && depth > 0.)) { return 0u; }
    var bits = 1u;
    let extent = lp_footprint(vec2u(hp), rt.size.zw);
    for (var y = 0u; y < extent.y; y++) {
        for (var x = 0u; x < extent.x; x++) {
            if (x + y == 0u) { continue; }
            let p = pixel + vec2i(i32(x), i32(y));
            let gn = textureLoad(rt_gb_n, p, 0);
            let q = rt_pos(p);
            let vd = dot(q.xyz, rt.fwd.xyz);
            if (!(gn.a >= .25 && q.w > 0. && vd > 0. && vd < rt.fade.y)) { continue; }
            let normal = normalize(gn.xyz * 2. - 1.);
            let segment = lp_origin(q.xyz, normal, vd) - start;
            let span = length(segment);
            // lp:observe inspection_route(34u, vec2u(p), 1u);
            if (!(span > 0. && span < 3.4028234e38)) { continue; }
            // lp:observe let before = inspection_queries;
            let blocker = rt_hit_ex(start, segment / span, 0., span, false, span + 1.);
            // lp:observe inspection_route(35u, vec2u(p), inspection_queries - before);
            if (!blocker.hit) {
                bits |= 1u << (x + 3u*y);
                // lp:observe inspection_route(36u, vec2u(p), 1u);
            }
        }
    }
    return bits;
}


// A point projected to x=64.1 lies between texel centers 63.5 and 64.5.
// Selecting 64 alone can cross an edge invisible in depth and normal.
// Reuse history only when every touched prior pixel belongs to the same
// validated half-rate receiver or shares a visible donor with it. The
// caller invalidates the entire history when the active extent changes.
fn lp_history_supported(uv: vec2f, center: vec2i, size: vec2u) -> bool {
    if (!(all(uv >= vec2f(0.)) && all(uv < vec2f(1.)))) { return false; }
    let f = uv * vec2f(size) - .5;
    let low = vec2i(floor(f));
    let high = vec2i(ceil(f));
    let prior = textureLoad(lp_support_prev, center, 0).xy;
    if (!lp_owns(prior.y, vec2u(center) * 2u, size)) { return false; }
    let last = max(vec2i(size) / 2, vec2i(1)) - 1;
    for (var y = low.y; y <= high.y; y++) {
        for (var x = low.x; x <= high.x; x++) {
            let p = clamp(vec2i(x, y), vec2i(0), vec2i(size) - 1);
            let hp = min(p / 2, last);
            let candidate = textureLoad(lp_support_prev, hp, 0).xy;
            if (!lp_owns(candidate.y, vec2u(p), size)) { return false; }
            if (any(hp != center) && !lp_common(prior.x, candidate.x, size)) { return false; }
        }
    }
    return true;
}

fn lp_supported(stencil: LpStencil, pixel: vec2i, c: vec3f, n: vec3f, depth: f32) -> bool {
    let start = lp_origin(c, n, depth);
    for (var i = 0u; i < 4u; i++) {
        if (stencil.weights[i] == 0.) { continue; }
        let p = lp_pixel(stencil.tile[i], rt.size.zw, u32(rt.cam.w));
        if (all(p == pixel)) { continue; }
        let normal = normalize(textureLoad(rt_gb_n, p, 0).xyz * 2. - 1.);
        let q = rt_pos(p).xyz;
        let segment = lp_origin(q, normal, dot(q, rt.fwd.xyz)) - start;
        let span = length(segment);
        if (!(span > 0.)) { return false; }
        // No near clip. Even a thin divider very close to an endpoint
        // invalidates the stencil. The distance-only mode keeps Earth's
        // cutout, foliage and water tests without shading the blocker.
        // lp:observe let before = inspection_queries;
        let blocker = rt_hit_ex(start, segment / span, 0., span, false, span + 1.);
        // lp:observe inspection_route(4u, vec2u(pixel), 1u);
        // lp:observe inspection_route(5u, vec2u(pixel), inspection_queries - before);
        if (blocker.hit) { return false; }
    }
    return true;
}
