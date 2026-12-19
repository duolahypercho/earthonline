// Copyright Epic Games, Inc. All Rights Reserved.
// Modified Code under the Unreal Engine EULA (LICENSE.txt).
// Ported from Unreal Engine 5.9.0, 3eff67728f3af055923319b71972e86b39cc77bd.
// Sources: LumenScreenTracing.ush 17–27, LumenReflectionResolve.usf 390–632,
// and LumenReflections.cpp 199–242. See ../../LICENSE.md for adaptations.

// Earth binds the ordinary half-resolution capture, one direction/cone
// record per eligible ray, and the same G-buffer used by the current pass.
@group(2) @binding(9) var lr_write: texture_storage_2d<rgba32float, write>;
@group(2) @binding(10) var lr_rays: texture_2d<f32>;

// LumenScreenTracing.ush 17-27, ApplyScreenSpaceRayBias. Reconstruct the
// corner at the same device depth as the centre, in eye-relative metres.
// Screen-space rays use receiver depth from Earth’s reversed-Z buffer.
fn lr_screen_origin(px: vec2i, center: vec4f, n: vec3f) -> vec3f {
    let uv = (vec2f(px) + 1.) / vec2f(rr.size.zw);
    let corner = look.inv_view_proj * vec4f(uv.x * 2. - 1., 1. - uv.y * 2., center.w, 1.);
    let offset = abs(dot(corner.xyz / corner.w - center.xyz, n)) * 2.;
    return center.xyz + n * offset;
}

// LumenReflectionTracing.usf 175–193 and RandomInterleavedGradientNoise.ush
// 12–19. The IGN input is the tracing texel centre and the 8-frame index.
fn lr_noise(pixel: vec2u, frame: u32) -> f32 {
    let uv = vec2f(pixel) + 0.5 + f32(frame % 8u) * (vec2f(47., 17.) * 0.695);
    return fract(52.9829189 * fract(dot(uv, vec2f(0.06711056, 0.00583715))));
}

fn lr_ray(v: vec3f, n: vec3f, rough: f32, pixel: vec2u) -> vec4f {
    let basis = rt_basis(n);
    return lr_direction(v, n, basis[0], basis[1], rough, rt_rand2(pixel, u32(rr.cam.w), 0x5bd1e995u));
}

// LumenReflectionResolve.usf 390-632 and LumenReflections.cpp 199-242.
// The existing bilateral composite owns upsampling. Reconstruct at the
// traced centres before Earth history and edge filters, with the default
// five taps and eight-pixel radius in tracing space. No anisotropy, hair,
// substrate closures or stochastic material selection in this pass.
@compute @workgroup_size(8, 8)
fn lr_resolve(@builtin(global_invocation_id) gid: vec3u) {
    if (any(gid.xy >= rr.size.xy)) { return; }
    let hp = vec2i(gid.xy);
    let px = hp * 2;
    let center = textureLoad(rr_in_a, hp, 0);
    let ray = textureLoad(lr_rays, hp, 0);
    let g = textureLoad(rr_in_b, hp, 0);
    let rough = textureLoad(rr_gb_c, px, 0).a;
    if (ray.w <= 0. || g.w <= 0. || rough <= 0.05) {
        textureStore(rr_out_a, hp, center);
        return;
    }
    let origin = rr_pos(px).xyz;
    let v = normalize(-origin);
    let r2 = rough * rough;
    let a2 = r2 * r2;
    let pre = max(look.key.w, 0.);
    let weight = max(lr_weight(v, g.xyz, a2, ray.xyz, ray.w), 0.001);
    var sum = vec4f(lr_encode(center.rgb, pre), 1.) * weight;
    var nearest = center.a;
    let seed = vec2u(rt_rand2(gid.xy, u32(rr.cam.w), 0x4a3fb833u) * 65536.);
    let radius = 16. * clamp(rough * 8., 0., 1.);
    for (var i = 0u; i < 5u; i++) {
        let point = floor(vec2f(px) + lr_disk(i, 5u, seed) * radius + 0.5);
        let neighbor = clamp(vec2i(point) / 2, vec2i(0), vec2i(rr.size.xy) - 1);
        let r = textureLoad(lr_rays, neighbor, 0);
        if (!lr_valid_tap(point, rr.size.xy * 2u, r.w, textureLoad(rr_in_b, neighbor, 0).w)) { continue; }
        let s = textureLoad(rr_in_a, neighbor, 0);
        let delta = rr_pos(neighbor * 2).xyz - origin;
        let dir = lr_to_neighbor(delta, r.xyz, s.a, center.a);
        let w = lr_weight(v, g.xyz, a2, dir, r.w);
        if (w > 1e-6) {
            sum += vec4f(lr_encode(s.rgb, pre), 1.) * w;
            nearest = min(nearest, s.a);
        }
    }
    textureStore(rr_out_a, hp, vec4f(lr_resolved(sum, center.rgb, pre), nearest));
}
