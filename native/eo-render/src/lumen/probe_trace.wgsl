// Copyright Epic Games, Inc. All Rights Reserved.
// Modified Code under the Unreal Engine EULA (LICENSE.txt).
// Ported from Unreal Engine 5.9.0, 3eff67728f3af055923319b71972e86b39cc77bd.
// See ../../LICENSE.md for the upstream paths, adaptations and scope.
//
// LumenScreenProbeCommon.ush 73-78, 141-146 and MonteCarlo.ush 66-71.
// Uniform probes use the same eight Hammersley16 offsets for sampling and
// interpolation. Clamp the last tile to the actual (possibly odd) viewport.
fn lp_jitter(frame: u32) -> vec2u {
    let index = frame % 8u;
    return vec2u(index * 2u, reverseBits(index) >> 28u);
}

fn lp_grid(size: vec2u) -> vec2u {
    return (size + 15u) / 16u;
}

fn lp_pixel(tile: vec2u, size: vec2u, frame: u32) -> vec2i {
    return vec2i(min(tile * 16u + lp_jitter(frame), size - 1u));
}

// LumenScreenProbeTracingCommon.ush 9-22, 81-135, direct (non-importance)
// path. Fixed texel centers make the traced and integrated rays identical.
// MonteCarlo.ush 157-174, based on Clarberg 2008, "Fast Equal-Area Mapping
// of the (Hemi)Sphere using SIMD".
// https://fileadmin.cs.lth.se/graphics/research/papers/2008/simdmapping/clarberg_simdmapping08_preprint.pdf
// Keep X,Y,Z in Earth world space (Y up). No Z-up swizzle between normal,
// ray query and integration. The octahedron pole is still along Z.
fn lp_direction(coord: vec2u) -> vec3f {
    let uv = (vec2f(coord) + .5) * .25 - 1.;
    let d = 1. - (abs(uv.x) + abs(uv.y));
    let r = 1. - abs(d);
    var phi = 0.;
    if (r != 0.) {
        phi = (LK_PI * .25) * ((abs(uv.y) - abs(uv.x)) / r + 1.);
    }
    let f = r * sqrt(2. - r * r);
    return vec3f(f * sign(uv.x) * abs(cos(phi)), f * sign(uv.y) * abs(sin(phi)), sign(d) * (1. - r * r));
}

// lp:trace-only
// LumenScreenProbeGather.usf 120-136 and LumenScreenProbeTracingCommon.ush
// 107-121. Each 8x8 group owns one probe. Store unweighted incident RGB
// plus Earth's independent unoccluded fraction. An invalid lane is never
// selected by receiver interpolation. A real black ray remains valid.
@compute @workgroup_size(8, 8)
fn rt_trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tile = gid.xy / 8u;
    if (any(tile >= lp_grid(rt.size.zw))) { return; }
    let px = lp_pixel(tile, rt.size.zw, u32(rt.cam.w));
    let gn = textureLoad(rt_gb_n, px, 0);
    let c = rt_pos(px);
    let vd = dot(c.xyz, rt.fwd.xyz);
    let hp = vec2i(gid.xy);
    if (!(gn.a >= .25 && c.w > 0. && vd > 0. && vd < rt.fade.y)) {
        textureStore(rt_out_a, hp, vec4f(0.));
        return;
    }
    // lp:observe if (all(gid.xy % 8u == vec2u(0u))) { atomicAdd(&lp_counts[0], 1u); }
    // lp:observe atomicAdd(&lp_counts[1], 1u);
    let d = lp_direction(gid.xy % 8u);
    let need_hw = true;
    // lp:earth-origin
    // lp:earth-radiance
    // lp:observe lp_record_route(gid.xy, need_hw, lp_tag);
    // The legacy firefly bound is defined in irradiance units for a
    // cosine-distributed ray. Convert back before numerical integration.
    var irr = l * LK_PI;
    // lp:earth-limit
    textureStore(rt_out_a, hp, vec4f(irr / LK_PI, open));
}
