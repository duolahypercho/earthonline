// Copyright Epic Games, Inc. All Rights Reserved.
// Modified Code under the Unreal Engine EULA (LICENSE.txt).
// Ported from Unreal Engine 5.9.0, 3eff67728f3af055923319b71972e86b39cc77bd.
// See ../../LICENSE.md for the upstream paths, adaptations and scope.
//
// LumenScreenProbeGather.usf, ScreenProbeIntegrateCS. Opaque method 2,
// uniform grid, deterministic four-corner interpolation. No adaptive
// placement, foliage, bent-normal occlusion or material AO in this slice.
// Earth retains its downstream AO and material response.

// Compute the directions once per 8x8 group, before rejecting any lane.
var<workgroup> lp_directions: array<vec3f, 64>;
fn lp_prepare(gid: vec2u) {
    let coord = gid % 8u;
    lp_directions[coord.y * 8u + coord.x] = lp_direction(coord);
    workgroupBarrier();
}

struct LpStencil {
    tile: array<vec2u, 4>,
    weights: vec4f,
    reason: u32,
}

// CalculateUniformUpsampleInterpolationWeights (150-213). One-pixel
// expansion on each side. Replicate the final tile beyond its center,
// including the collapsed grid of a thumbnail. This avoids extrapolation
// and unsigned underflow at partial tiles and odd viewport edges.
fn lp_stencil(pixel: vec2u, size: vec2u, frame: u32) -> LpStencil {
    let jitter = lp_jitter(frame);
    let coord = max(pixel, jitter) - jitter;
    let last = lp_grid(size) - 1u;
    let base = min(coord / 16u, last);
    let f = vec2f(coord - base * 16u + 1u) / 18.;
    let tiles = array<vec2u, 4>(base, min(base + vec2u(1, 0), last),
        min(base + vec2u(0, 1), last), min(base + 1u, last));
    let w = vec4f(1.-f.x, f.x, 1.-f.x, f.x) * vec4f(1.-f.y, 1.-f.y, f.y, f.y);
    return LpStencil(tiles, w, 0u);
}

// Plane distance is relative to receiver depth. Opaque interpolation and
// fallback scales from LumenScreenProbeGather.cpp 2242-2245. The weaker
// fallback is tried only below the reference minimum support (1223-1239).
fn lp_resolve(stencil: LpStencil, depth: f32, distances: vec4f, valid: vec4f) -> LpStencil {
    var sample = stencil;
    let relative = distances / depth;
    let squared = relative * relative;
    let base = stencil.weights * valid;
    sample.weights = base * exp2(-10000. * squared);
    sample.reason = 1u;
    let one = vec4f(1.);
    if (dot(sample.weights, one) < .01) {
        sample.weights = base * exp2(-1000. * squared);
        sample.reason = 2u;
    }
    let total = dot(sample.weights, one);
    if (total >= .01) {
        sample.weights /= total;
    } else {
        sample.reason = select(4u, 3u, any(valid > vec4f(0.)));
        sample.weights = vec4f(0.);
    }
    return sample;
}

fn lp_select(pixel: vec2u, position: vec3f, normal: vec3f, depth: f32) -> LpStencil {
    let stencil = lp_stencil(pixel, rt.size.zw, u32(rt.cam.w));
    var distances = vec4f(0.);
    var valid = vec4f(0.);
    for (var i = 0u; i < 4u; i++) {
        let p = lp_pixel(stencil.tile[i], rt.size.zw, u32(rt.cam.w));
        let c = rt_pos(p);
        let vd = dot(c.xyz, rt.fwd.xyz);
        if (textureLoad(rt_gb_n, p, 0).a >= .25 && c.w > 0. && vd > 0. && vd < rt.fade.y) {
            distances[i] = abs(dot(c.xyz - position, normal));
            valid[i] = 1.;
        }
    }
    return lp_resolve(stencil, depth, distances, valid);
}

struct LpIntegral {
    irradiance: vec3f,
    open: f32,
    directions: u32,
    angular: vec2f,
}

// ScreenProbeIntegrateCS 1371-1451. Keep the strict positive hemisphere
// predicate even when a tangent bin lies exactly on the equator. At 8x8
// an axial Z normal has 24 positive bins versus the usual 32, a known
// quadrature discontinuity. Counts depend on direction, never on brightness.
fn lp_integral(stencil: LpStencil, n: vec3f, v: vec3f, roughness: f32) -> LpIntegral {
    var sum = vec4f(0.);
    var count = 0u;
    var angular = vec2f(0.);
    for (var i = 0u; i < 64u; i++) {
        let d = lp_directions[i];
        let nl = dot(d, n);
        if (nl > 0.) {
            let coord = vec2u(i % 8u, i / 8u);
            var incident = vec4f(0.);
            for (var j = 0u; j < 4u; j++) {
                if (stencil.weights[j] > 0.) {
                    let p = stencil.tile[j] * 8u + coord;
                    incident += textureLoad(rt_in_a, vec2i(p), 0) * stencil.weights[j];
                    // lp:observe lp_observe_incident(p, stencil.weights[j] * saturate(nl));
                }
            }
            let weighted = incident * saturate(nl);
            sum += weighted;
            count++;
// sf:SURFACE_LIGHTING+
            // Earth uses a separate directional luma ratio for rough finishes.
            angular += lk_luma(weighted.rgb) * vec2f(rt_broad_weight(n, v, d, roughness), 1.);
// sf:end
        }
    }
    let factor = 2. * LK_PI / max(1., f32(count));
    // Upstream's Lambert at line 1471 is deferred to Earth's shared
    // composite. RGB remains irradiance. The visibility share is unitless.
    return LpIntegral(sum.rgb * factor, sum.a * (factor / LK_PI), count, angular * factor);
}

// A rejected stencil falls through to the original per-receiver Earth
// gather. Never replace missing support with accepted black.
fn lp_receiver(pixel: vec2i, hp: vec2i, c: vec3f, n: vec3f, depth: f32) -> bool {
    let stencil = lp_select(vec2u(pixel), c, n, depth);
    // lp:observe atomicAdd(&lp_counts[4], 1u);
    if (stencil.reason > 2u) {
        // lp:observe atomicAdd(&lp_counts[7], 1u);
        // lp:observe lp_refused = stencil.reason;
        return false;
    }
    var roughness = 1.;
// sf:SURFACE_LIGHTING+
    roughness = textureLoad(rt_gb_finish, pixel, 0).a;
// sf:end
    let result = lp_integral(stencil, n, normalize(-c), roughness);
    // lp:observe atomicAdd(&lp_counts[4u + stencil.reason], 1u);
    // lp:observe let route = lp_route_word(stencil.reason, result.directions, select(lp_shares, vec3f(0.), lp_unknown));
    // lp:observe textureStore(lp_support, hp, vec4u(route));
    textureStore(rt_out_a, hp, vec4f(result.irradiance, result.open));
    textureStore(rt_out_b, hp, vec4f(n, depth));
// sf:SURFACE_LIGHTING+
    textureStore(rt_out_c, hp, vec4f(result.angular, 0., 0.));
// sf:end
    return true;
}
