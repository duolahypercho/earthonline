// (`--probe-share-rest`; probe_rest.rs) A blocked probe loses its own weight, not the other
// three's. lp_rest_code() is mode * 2 + T: mode 0 the rule as it was (one blocked ray refuses
// the receiver); 1 a probe under 2^-20 of the weight gets no ray and no weight; 2 as 1, and a
// blocked probe drops out: the receiver keeps the open ones, renormalised, when their share of
// the weight is at least T. A blocked probe is never read. An open one lies on the receiver's
// plane by its weight, so what is given up is the light's change along that plane.

const LP_LEAST_WEIGHT: f32 = 9.5367431640625e-7; // 2^-20

// The weights the receiver reads with when `lp_rest_kept`.
var<private> lp_rest_weights: vec4f;
var<private> lp_rest_kept: bool;

fn lp_used(stencil: LpStencil) -> LpStencil {
    var used = stencil;
    if (lp_rest_kept) { used.weights = lp_rest_weights; }
    return used;
}

fn lp_supported(stencil: LpStencil, pixel: vec2i, c: vec3f, n: vec3f, depth: f32) -> bool {
    lp_rest_kept = false;
    let code = lp_rest_code();
    let mode = u32(code * .5);
    let least = code - 2. * f32(mode);
    var ask = stencil.weights;
    if (mode != 0u) { ask = select(vec4f(0.), ask, ask >= vec4f(LP_LEAST_WEIGHT)); }
    var used = ask;
    var open = 0.;
    var shut = 0.;
    let start = lp_origin(c, n, depth);
    for (var k = 0u; k < 4u; k++) {
        var i = k;
        // mode 2 asks the heaviest first: a refusal is then known soonest
        if (mode == 2u) {
            i = 0u;
            for (var j = 1u; j < 4u; j++) {
                if (ask[j] > ask[i]) { i = j; }
            }
        }
        let weight = ask[i];
        if (weight == 0.) { continue; }
        ask[i] = 0.;
        let p = lp_pixel(stencil.tile[i], rt.size.zw, u32(rt.cam.w));
        if (all(p == pixel)) {
            open += weight;
            continue;
        }
        let normal = normalize(textureLoad(rt_gb_n, p, 0).xyz * 2. - 1.);
        let q = rt_pos(p).xyz;
        let segment = lp_origin(q, normal, dot(q, rt.fwd.xyz)) - start;
        let span = length(segment);
        var blocked = !(span > 0.);
        // No near clip. Even a thin divider very close to an endpoint
        // blocks the probe. The query keeps Earth's cutout, foliage
        // and water tests without shading the blocker.
        // lp:observe let before = inspection_queries;
        if (!blocked) { blocked = rt_blocked(start, segment / span, 0., span); }
        // lp:observe inspection_route(4u, vec2u(pixel), 1u);
        // lp:observe inspection_route(5u, vec2u(pixel), inspection_queries - before);
        if (!blocked) {
            open += weight;
            continue;
        }
        if (mode != 2u) { return false; }
        used[i] = 0.;
        shut += weight;
        // the open share can no longer reach T
        if (1. - shut < least) { return false; }
    }
    if (mode != 0u) {
        let total = dot(used, vec4f(1.));
        if (!(total > 0.) || (shut > 0. && open < least)) { return false; }
        lp_rest_weights = used / total;
        lp_rest_kept = true;
    }
    return true;
}
