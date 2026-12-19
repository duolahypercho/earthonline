// Copyright Epic Games, Inc. All Rights Reserved.
// Modified Code under the Unreal Engine EULA (LICENSE.txt).
// Ported from Unreal Engine 5.9.0, 3eff67728f3af055923319b71972e86b39cc77bd.
// See ../../LICENSE.md for the upstream paths, adaptations and scope.
//
// LumenScreenTracing.ush:28-62, HZBTracing.ush:34-243. Closest reversed-Z
// with point samples, full-resolution refinement and no wave termination.
// Earth supplies the biased camera-relative start, unit direction and
// random variate from its receiver. An uncertain trace must go to hardware.
// ls:bindings

struct LumenScreenHit {
    radiance: vec3f,
    distance: f32,
    // 0 unavailable, 1 accepted, 2 outside, 3 unresolved, 4 thickness,
    // 5 uncertain, 6 history depth, 7 edge, 8 material or moving object.
    reason: u32,
}

fn ls_reject(reason: u32) -> LumenScreenHit {
    return LumenScreenHit(vec3f(0.), 0., reason);
}

fn ls_relative(uvz: vec3f) -> vec3f {
    let h = look.inv_view_proj * vec4f(uvz.xy * vec2f(2., -2.) + vec2f(-1., 1.), uvz.z, 1.);
    return h.xyz / h.w;
}

fn ls_project(clip: vec4f) -> vec3f {
    let ndc = clip.xyz / clip.w;
    return vec3f(ndc.xy * vec2f(.5, -.5) + .5, ndc.z);
}

// Line-box exit, including the device-depth bounds. Parallel axes
// cannot constrain a segment that starts inside.
fn ls_exit(p: f32, d: f32, upper: f32) -> f32 {
    if (d > 0.) { return (upper - p) / d; }
    if (d < 0.) { return -p / d; }
    return 1.;
}

fn ls_next_tile(here: vec2f, start: vec2f, reciprocal: vec2f, offset: vec2f, cell: vec2f) -> f32 {
    let bounds = (floor(here / cell) + offset) * cell;
    let times = (bounds - start) * reciprocal;
    return min(times.x, times.y);
}

fn ls_z(point: vec2f, level: i32) -> f32 {
    if (level < 0) {
        let p = vec2u(point * vec2f(textureDimensions(ls_closest) * 2u));
        return textureLoad(LS_depth, min(p, LS.size.zw - 1u), 0);
    }
    let i = min(level, i32(textureNumLevels(ls_closest)) - 1);
    let dims = textureDimensions(ls_closest, i);
    return textureLoad(ls_closest, min(vec2u(point * vec2f(dims)), dims - 1u), i).x;
}

// SSRTRayCast.ush:675-682. Evaluate at current and previous clip positions.
fn ls_vignette(uv: vec2f) -> f32 {
    let edge = saturate(abs(uv * 2. - 1.) * 5. - 4.);
    return saturate(1. - dot(edge, edge));
}

fn ls_inside(uv: vec2f) -> bool {
    return all(uv >= vec2f(0.)) && all(uv < vec2f(1.));
}

// LumenScreenProbeTracing.usf:279-342, LumenPosition.ush:39-62.
// Earth's agent velocity contains no prior device Z. Reject those pixels
// rather than accepting the static background's depth for a moving agent.
fn ls_validate(screen: vec3f, start: vec3f, jitter: f32) -> LumenScreenHit {
    let p = vec2u(screen.xy * vec2f(LS.size.zw));
    let alpha = textureLoad(LS_gb_n, p, 0).w;
    if (!(alpha >= .5 && alpha < .85)) { return ls_reject(8u); }
    if (all(textureDimensions(ls_motion) >= LS.size.zw) && textureLoad(ls_motion, p, 0).x <= 1000.) {
        return ls_reject(8u);
    }
    let point = ls_relative(screen);
    let last_clip = LS.prev_vp * vec4f(point + LS.cam.xyz, 1.);
    if (!(last_clip.w > 0.)) { return ls_reject(6u); }
    let last = ls_project(last_clip);
    if (!ls_inside(last.xy) || !(last.z > 0. && last.z <= 1.)) { return ls_reject(6u); }
    if (min(ls_vignette(screen.xy), ls_vignette(last.xy)) < jitter) { return ls_reject(7u); }
    let z = textureLoad(ls_history_z, vec2u(last.xy * vec2f(LS.size.zw)), 0).x;
    if (!(z > 0. && abs(z - last.z) < .005 * mix(.5, 2., jitter))) { return ls_reject(6u); }
    // Earth compatibility: the UE perspective device-Z gate above becomes
    // permissive at long distances. Also require the existing rt_temporal
    // agreement in metres. Previous reversed Z = slope + near / viewDepth;
    // derive both terms from the previous projection, even when near changes.
    let forward = vec3f(LS.prev_vp[0].w, LS.prev_vp[1].w, LS.prev_vp[2].w);
    let slope = dot(forward, vec3f(LS.prev_vp[0].z, LS.prev_vp[1].z, LS.prev_vp[2].z));
    if (!(z > slope)) { return ls_reject(6u); }
    let previous_depth = last_clip.w * (last.z - slope) / (z - slope);
    if (!(previous_depth > 0. && abs(previous_depth - last_clip.w) <= .03 * last_clip.w + .1)) {
        return ls_reject(6u);
    }
    let xy = vec2u(last.xy * vec2f(textureDimensions(LS_prev_hdr)));
    let incident = textureLoad(LS_prev_hdr, xy, 0).rgb;
    if (!all(abs(incident) <= vec3f(65504.))) { return ls_reject(6u); }
    return LumenScreenHit(max(incident, vec3f(0.)), distance(point, start), 1u);
}

fn lumen_trace_screen(eye_origin: vec3f, direction: vec3f, t_max: f32, jitter: f32) -> LumenScreenHit {
    if (!(LS.prev_cam.w > .5) || any(textureDimensions(LS_prev_hdr) <= vec2u(1u)) ||
        any(textureDimensions(ls_history_z) < LS.size.zw) || any(LS.size.zw <= vec2u(1u))) {
        return ls_reject(0u);
    }
    let clip0 = look.view_proj_rel * vec4f(eye_origin, 1.);
    if (!(clip0.w > 0.) || any(abs(clip0.xy) > vec2f(clip0.w))) { return ls_reject(2u); }
    let uv0 = ls_project(clip0);
    if (!ls_inside(uv0.xy) || !(uv0.z > 0. && uv0.z <= 1.)) { return ls_reject(2u); }

    let view_d = dot(direction, LS.fwd.xyz);
    var span = t_max;
    if (view_d < 0.) { span = min(span, -.99 * clip0.w / view_d); }
    let clip1 = look.view_proj_rel * vec4f(eye_origin + span * direction, 1.);
    if (!(clip1.w > 0. && span > 0.)) { return ls_reject(2u); }
    let unit = 1. / vec2f(textureDimensions(ls_closest));
    let factor = vec2f(LS.size.zw) * .5 * unit;
    let begin = vec3f(uv0.xy * factor, uv0.z);
    let full = (ls_project(clip1) - uv0) * vec3f(factor, 1.);
    let exit = min(1., min(ls_exit(begin.x, full.x, factor.x),
        min(ls_exit(begin.y, full.y, factor.y), ls_exit(begin.z, full.z, 1.))));
    let d = full * exit;
    if (!(dot(d.xy, d.xy) > 0.)) { return ls_reject(3u); }
    let inv = 1. / select(d.xy, vec2f(1e-30), d.xy == vec2f(0.));
    let offset = select(vec2f(1.005), vec2f(-.005), d.xy < vec2f(0.));
    // Skip the starting full-resolution pixel, ascend on clear tiles and
    // descend at the nearest XY or Z boundary. Relative thickness is tested
    // only when the descent reaches a full-resolution surface.
    var t = ls_next_tile(begin.xy, begin.xy, inv, offset, unit * .5);
    var level = -1;
    for (var step = 0u; step < 50u && level >= -1 && t < 1.; step++) {
        let here = begin + t * d;
        let z = ls_z(here.xy, level);
        let edge = ls_next_tile(here.xy, begin.xy, inv, offset, unit * exp2(f32(level)));
        var plane = 1.;
        if (d.z < 0.) { plane = (z - begin.z) / d.z; }
        let boundary = min(plane, edge);
        let above = here.z > z;
        if (above) { t = boundary; }
        level += select(-1, 1, above && boundary != plane);
    }
    if (!(level < -1 && t >= 0. && t < 1.)) { return ls_reject(3u); }
    let hit = begin + t * d;
    let uv = hit.xy / factor;
    if (!ls_inside(uv)) { return ls_reject(2u); }
    let z = ls_z(hit.xy, -1);
    if (!(z > 0.)) { return ls_reject(4u); }
    let scene_depth = dot(ls_relative(vec3f(uv, z)), LS.fwd.xyz);
    let ray_depth = dot(ls_relative(vec3f(uv, hit.z)), LS.fwd.xyz);
    // Reflection rays use the narrower tolerance and reproject the tile.
    let thickness = select(.02, .005, LS_REFLECTION);
    if (!(ray_depth - scene_depth < thickness * max(scene_depth, 1e-7))) { return ls_reject(4u); }

    // Reject thin or ambiguous hits if the ray comes out in front of
    // closest depth again within four base-HZB steps.
    let remaining = begin + d - hit;
    let fraction = min(length(d.xy * unit * 4.) / max(length(remaining.xy), 1e-30), 1.);
    // Four steps are the non-foliage-classification GI permutation.
    // LumenReflectionTracing.usf passes zero steps and uses hit tile Z.
    for (var i = 0u; !LS_REFLECTION && i < 4u; i++) {
        let check = hit + (f32(i) * .25 * fraction) * remaining;
        if (all(check.xy > vec2f(0.)) && all(check.xy < factor) && check.z > ls_z(check.xy, 0)) {
            return ls_reject(5u);
        }
    }
    return ls_validate(vec3f(uv, select(hit.z, z, LS_REFLECTION)), eye_origin, jitter);
}
