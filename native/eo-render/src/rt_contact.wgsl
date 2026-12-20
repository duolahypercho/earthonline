// Ray-traced contact grounding, the near-field occlusion (`--rt-contact`, rt_contact.rs):
// four compute stages at the occlusion target's half resolution, run after `encode_ao`
// (surfaces_ao.wgsl, or the screen-space gather with `--screen-gi`) has written the target
// and before the next frame's lit passes read it through `ao_fetch` (surfaces_ao_use.wgsl).
// rt_scene.rs `module_source` prepends `enable wgpu_ray_query;`, `look_common_source()`,
// the street constants and `rt_scene.wgsl` (group 0: `look`, `rt_acc`, `rt_dyn`, `rt_cosine`).
//
//  * `ct_trace`: the world position from the full-resolution depth at the texel's own pixel
//    (the one the occlusion pass reads, so the view depth matches `lk_ao_z`), the normal from
//    the depth's cross-differences (the smaller-slope side, so edges stay sharp), then a few
//    cosine-distributed hardware rays over the near field (`reach`, 2 m). A hit at distance t
//    occludes by (1 - t / reach)^2 (near hits count most: a tyre's patch, a shoe's sole, a
//    bollard's foot, the gap under a roof unit, the inner corner of a reveal). Canopy proxies
//    are stepped past (the leaves are not their proxies); a dynamic stand-in's back face is a
//    ray leaving the traced pose or LOD it starts inside (a walker's posed arm, a car's LOD1
//    shell), not an occluder.
//  * `ct_temporal`: camera reprojection with depth and normal rejection (as `ao_fetch` tests
//    depth), history capped by the reprojection's speed and clamped to this frame's 3 x 3
//    neighbourhood, so a car that drives off leaves no dark patch behind.
//  * `ct_atrous` (steps 1 and 2): an edge-stopping 3 x 3 filter (the point's plane and its
//    normal), so the occlusion never crosses a silhouette; the last step folds the result into
//    the occlusion target: sky visibility x v, bounce x v (v the traced visibility raised to
//    the strength, with a floor), faded out by the traced scene's dynamic ranges.

struct RtCon {
    // xyz the eye, w the frame index (exact in f32 up to 2^23)
    cam: vec4<f32>,
    // xyz camera forward, w the near-field reach (m)
    fwd: vec4<f32>,
    // previous frame world -> clip
    prev_vp: mat4x4<f32>,
    // xyz previous eye, w 1.0 when the history is usable
    prev_cam: vec4<f32>,
    // xyz previous forward, w spare
    prev_fwd: vec4<f32>,
    // x strength (exponent on the traced visibility), y fade start (m), z fade end (m),
    // w max temporal history frames
    params: vec4<f32>,
    // x rays a texel a frame, y the visibility's floor, z origin offset per metre of view depth,
    // w debug (1: the traced visibility alone in the target's alpha, 2: the target untouched)
    params2: vec4<f32>,
    // xy half-resolution size (the occlusion target's), zw the depth's
    size: vec4<u32>,
};

@group(1) @binding(0) var<uniform> ct: RtCon;
@group(1) @binding(1) var ct_depth: texture_depth_2d;
// the occlusion target as `encode_ao` left it (a copy) and the target itself.
@group(1) @binding(3) var ct_gtao: texture_2d<f32>;
@group(1) @binding(4) var ct_ao_out: texture_storage_2d<rgba16float, write>;

// Stage-local targets (group 2):
//  * trace:    out_a (4: cur rgba16f: vis, nearest hit), out_b (5: g rgba32f: normal, view depth)
//  * temporal: in_a (0: cur), in_b (1: g), in_c (2: prev g), in_d (3: prev hist),
//              out_a (4: hist rgba16f: vis, frames)
//  * atrous:   in_a (0: src), in_b (1: g), out_a (4: dst), step (7: x step, y last)
@group(2) @binding(0) var ct_in_a: texture_2d<f32>;
@group(2) @binding(1) var ct_in_b: texture_2d<f32>;
@group(2) @binding(2) var ct_in_c: texture_2d<f32>;
@group(2) @binding(3) var ct_in_d: texture_2d<f32>;
@group(2) @binding(4) var ct_out_a: texture_storage_2d<rgba16float, write>;
@group(2) @binding(5) var ct_out_b: texture_storage_2d<rgba32float, write>;
@group(2) @binding(7) var<uniform> ct_step: vec4<u32>;

const CT_NONE: f32 = -1.0;

// Camera-relative position of a full-resolution pixel; w the raw depth (0: sky, reverse-Z).
fn ct_pos(px: vec2<i32>) -> vec4<f32> {
    let dims = vec2<i32>(ct.size.zw);
    let p = clamp(px, vec2<i32>(0), dims - 1);
    let d = textureLoad(ct_depth, p, 0);
    let uv = (vec2<f32>(p) + 0.5) / vec2<f32>(dims);
    let w = look.inv_view_proj * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, max(d, 1e-9), 1.0);
    return vec4<f32>(w.xyz / w.w, d);
}

// The step to a neighbour (sky: none, so the other side is taken).
fn ct_step_to(px: vec2<i32>, p: vec3<f32>) -> vec3<f32> {
    let q = ct_pos(px);
    if (q.w <= 0.0) {
        return vec3<f32>(1e6);
    }
    return q.xyz - p;
}

// The surface normal from the depth, the smaller step on each axis (GTAO's), toward the eye.
fn ct_normal(px: vec2<i32>, p: vec3<f32>) -> vec3<f32> {
    let r = ct_step_to(px + vec2<i32>(1, 0), p);
    let l = -ct_step_to(px - vec2<i32>(1, 0), p);
    let d = ct_step_to(px + vec2<i32>(0, 1), p);
    let u = -ct_step_to(px - vec2<i32>(0, 1), p);
    let dx = select(l, r, dot(r, r) < dot(l, l));
    let dy = select(u, d, dot(d, d) < dot(u, u));
    var n = cross(dy, dx);
    let len2 = dot(n, n);
    if (!(len2 > 1e-20) || dot(dx, dx) > 1e10 || dot(dy, dy) > 1e10) {
        return normalize(-p); // a lone pixel: face the eye
    }
    n = n * inverseSqrt(len2);
    if (dot(n, -p) < 0.0) {
        n = -n;
    }
    return n;
}

// Camera-relative point at view depth `vd` through half-resolution texel `hp`'s pixel.
fn ct_rel(hp: vec2<i32>, vd: f32) -> vec3<f32> {
    let dims = vec2<f32>(ct.size.zw);
    let uv = (vec2<f32>(hp * 2) + 0.5) / dims;
    let w = look.inv_view_proj * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0);
    let dir = w.xyz / w.w;
    return dir * (vd / max(dot(dir, ct.fwd.xyz), 1e-6));
}

// A traced triangle (object-space corners `a`, `b`, `c`) lying along the shaded surface
// (`p_surf`, normal `n`) within 0.2 m of its plane at the hit: the traced LOD, street or kerb
// mesh a few centimetres over or in front of the drawn one (a coincident layer, not a blocker).
// Without this the drawn gutter under a traced pavement edge, or a drawn wall behind its traced
// shell, reads as a crevice and goes black.
fn ct_coincident(w2o: mat4x3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, hit_w: vec3<f32>, p_surf: vec3<f32>, n: vec3<f32>) -> bool {
    // the inverse transpose of the instance's linear part: (n_obj^T W2O)^T
    let nw = (cross(b - a, c - a) * w2o).xyz;
    let l2 = dot(nw, nw);
    if (!(l2 > 1e-24)) {
        return false;
    }
    return abs(dot(nw, n)) * inverseSqrt(l2) > 0.9 && dot(hit_w - p_surf, n) < 0.2;
}

// The nearest occluding hit along `d` within [tmin, reach] (reach: none), from `o` off the
// shaded surface (`p_surf`, normal `n`).
fn ct_hit(o: vec3<f32>, d: vec3<f32>, tmin: f32, reach: f32, p_surf: vec3<f32>, n: vec3<f32>) -> f32 {
    var rq: ray_query;
    var cur_t = tmin;
    for (var step = 0u; step < 4u; step = step + 1u) {
        if (cur_t >= reach) {
            break;
        }
        rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_NONE, RT_MASK_SCENE, cur_t, reach, o, d));
// sf:TRACE_CUTOUTS+
        while (rayQueryProceed(&rq)) {
            let c = rayQueryGetCandidateIntersection(&rq);
            if (c.kind == RAY_QUERY_INTERSECTION_TRIANGLE && (c.instance_custom_data & RT_DYN_BIT) == 0u && rt_covers(c)) {
                rayQueryConfirmIntersection(&rq);
            }
        }
// sf:TRACE_CUTOUTS-
        while (rayQueryProceed(&rq)) {}
// sf:end
        let h = rayQueryGetCommittedIntersection(&rq);
        if (h.kind != RAY_QUERY_INTERSECTION_TRIANGLE) {
            break;
        }
        let hit_w = o + d * h.t;
        if ((h.instance_custom_data & RT_DYN_BIT) == 0u) {
            // the city's static geometry (kit, streets, terrain, models, landmarks)
            let g = rt_geos[h.instance_custom_data + h.geometry_index];
            let at = g.first_index + 3u * h.primitive_index;
            let a = rt_vpos(g.base_vertex + rt_idx[at]);
            let b = rt_vpos(g.base_vertex + rt_idx[at + 1u]);
            let c = rt_vpos(g.base_vertex + rt_idx[at + 2u]);
            if (ct_coincident(h.world_to_object, a, b, c, hit_w, p_surf, n)) {
                cur_t = h.t + 0.01;
                continue;
            }
        }
        if ((h.instance_custom_data & RT_DYN_BIT) != 0u) {
            let slot = h.instance_custom_data & 0x7fffffu;
            let ib = slot * RT_DYN_INST_WORDS;
            let geo_base = rt_dyn[ib + 4u];
            let kind = rt_dyn[ib + 5u];
            let gb = RT_DYN_GEO_BASE_W + (geo_base + h.geometry_index) * RT_DYN_GEO_WORDS;
            let v_rel = rt_dyn[gb];
            let i_rel = rt_dyn[gb + 1u];
            let part_flags = rt_dyn[gb + 2u];
            let ia = RT_DYN_IDX_BASE_W + i_rel + 3u * h.primitive_index;
            let i0 = v_rel + rt_dyn[ia];
            let i1 = v_rel + rt_dyn[ia + 1u];
            let i2 = v_rel + rt_dyn[ia + 2u];
            let w0 = rt_dyn[RT_DYN_VERT_BASE_W + i0 * 5u + 4u];
            let vtag = u32(round(unpack4x8unorm(w0).a * 255.0));
            // Exact blades have two real sides. Respect the caller's tmin,
            // without the enclosing proxy's exit and coincident-layer skips.
            if (kind == RT_DYN_KIND_PROP && vtag == RT_DYN_VTAG_BLADE) { return h.t; }
            if (part_flags == RT_DYN_PART_FOLIAGE || vtag == RT_DYN_VTAG_FOLIAGE) {
                cur_t = h.t + 0.05; // a canopy proxy: the leaves are drawn, the proxy is not
                continue;
            }
            // The stand-in's own normal at the hit (object space) against the ray in object
            // space (the inverse transform keeps the side right under a non-uniform scale).
            let bw0 = 1.0 - h.barycentrics.x - h.barycentrics.y;
            let vn0 = unpack4x8snorm(rt_dyn[RT_DYN_VERT_BASE_W + i0 * 5u + 3u]).xyz;
            let vn1 = unpack4x8snorm(rt_dyn[RT_DYN_VERT_BASE_W + i1 * 5u + 3u]).xyz;
            let vn2 = unpack4x8snorm(rt_dyn[RT_DYN_VERT_BASE_W + i2 * 5u + 3u]).xyz;
            let vn = vn0 * bw0 + vn1 * h.barycentrics.x + vn2 * h.barycentrics.y;
            let d_obj = (h.world_to_object * vec4<f32>(d, 0.0)).xyz;
            let back = dot(vn, d_obj) > 0.0;
            // A walker's pose is one of five pre-skinned ones: its back face is the ray leaving
            // the posed stand-in at any distance. A car's or a prop's is LOD1 round the drawn LOD0:
            // only close by (an open car floor seen from below still shades the street).
            let leaving = back && !rt_is_fig_blade(kind, part_flags) && (kind == RT_DYN_KIND_PERSON || h.t < 0.12);
            if (leaving || h.t < 0.012) {
                cur_t = h.t + 0.01;
                continue;
            }
            // A street prop's traced stand-in lying along the shaded surface (a kerb stop, a
            // plate, a grate laid on the pavement): a coincident layer. Not a car's floor (its
            // underbody at 0.15-0.3 m over the street is the contact this pass is for) nor a walker.
            if (kind == RT_DYN_KIND_PROP && ct_coincident(h.world_to_object, rt_dyn_vpos(i0), rt_dyn_vpos(i1), rt_dyn_vpos(i2), hit_w, p_surf, n)) {
                cur_t = h.t + 0.01;
                continue;
            }
        }
        return h.t;
    }
    return reach;
}

// ---------------------------------------------------------------------------
// Stage 1: trace. out_a (vis, nearest hit m, 0, 0), out_b (normal, view depth; CT_NONE: skipped).
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn ct_trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ct.size.x || gid.y >= ct.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let px = min(hp * 2, vec2<i32>(ct.size.zw) - 1);
    let reach = ct.fwd.w;
    let c = ct_pos(px);
    let vd = dot(c.xyz, ct.fwd.xyz);
    if (c.w <= 0.0 || vd <= 0.0 || vd >= ct.params.z) {
        textureStore(ct_out_a, hp, vec4<f32>(1.0, reach, 0.0, 0.0));
        textureStore(ct_out_b, hp, vec4<f32>(0.0, 1.0, 0.0, CT_NONE));
        return;
    }
    let n = ct_normal(px, c.xyz);
    let world = c.xyz + ct.cam.xyz;
    // Off the surface by a little more than the depth's step (and the drawn LOD's offset from
    // the traced one) at this distance; the first hit counted beyond tmin.
    let o = world + n * (0.004 + ct.params2.z * vd);
    let tmin = clamp(vd * 0.0006, 0.004, 0.03);
    let rays = max(u32(ct.params2.x + 0.5), 1u);
    let frame = u32(ct.cam.w);
    // Interleaved gradient noise per texel, stepped along R2 each frame; the rays of a texel
    // stratified in u (radius) and spread in phi by the golden ratio.
    let p_f = vec2<f32>(gid.xy);
    let ign0 = fract(52.9829189 * fract(dot(p_f, vec2<f32>(0.06711056, 0.00583715))));
    let ign1 = fract(52.9829189 * fract(dot(p_f + vec2<f32>(23.0, 11.0), vec2<f32>(0.06711056, 0.00583715))));
    let base = fract(vec2<f32>(ign0, ign1) + f32(frame % 4096u) * vec2<f32>(0.7548776662, 0.5698402910));
    var occ = 0.0;
    var near = reach;
    for (var i = 0u; i < rays; i = i + 1u) {
        let fi = f32(i);
        let u = fract(base + vec2<f32>(fi / f32(rays), fi * 0.6180339887));
        let d = rt_cosine(n, vec2<f32>(min(u.x, 0.999), u.y));
        let t = ct_hit(o, d, tmin, reach, world, n);
// sf:CONTACT_VISIBILITY+
        // (`--contact-visibility`) the ray's own visibility: hidden by geometry inside the
        // near field or open, so the mean is the share of the cosine-weighted sky left
        // (eo-look contact.rs `ray_hidden`).
        occ = occ + select(0.0, 1.0, t < reach);
// sf:CONTACT_VISIBILITY-
        let x = clamp(1.0 - t / reach, 0.0, 1.0);
        occ = occ + x * x;
// sf:end
        near = min(near, t);
    }
    let vis = clamp(1.0 - occ / f32(rays), 0.0, 1.0);
    textureStore(ct_out_a, hp, vec4<f32>(vis, near, 0.0, 0.0));
    textureStore(ct_out_b, hp, vec4<f32>(n, vd));
}

// ---------------------------------------------------------------------------
// Stage 2: temporal. Reprojected history (depth and normal tested), clamped to this frame's
// 3 x 3 neighbourhood on the same surface, capped by the reprojection's speed.
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn ct_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ct.size.x || gid.y >= ct.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let cur = textureLoad(ct_in_a, hp, 0);
    let g = textureLoad(ct_in_b, hp, 0);
    if (g.w < 0.0) {
        textureStore(ct_out_a, hp, vec4<f32>(1.0, 0.0, 0.0, 0.0));
        return;
    }
    let dims = vec2<i32>(ct.size.xy);
    let z_tol_n = 0.05 * g.w + min(0.20, 0.03 * g.w + 0.015);
    var m1 = 0.0;
    var m2 = 0.0;
    var cnt = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let q = clamp(hp + vec2<i32>(dx, dy), vec2<i32>(0), dims - 1);
            let gq = textureLoad(ct_in_b, q, 0);
            if (gq.w >= 0.0 && abs(gq.w - g.w) < z_tol_n && dot(gq.xyz, g.xyz) > 0.8) {
                let s = textureLoad(ct_in_a, q, 0).x;
                m1 = m1 + s;
                m2 = m2 + s * s;
                cnt = cnt + 1.0;
            }
        }
    }
    let mean = m1 / max(cnt, 1.0);
    let sigma = sqrt(max(m2 / max(cnt, 1.0) - mean * mean, 0.0));

    var hist = vec4<f32>(0.0);
    var vel_px = 0.0;
    var has_hist = false;
    if (ct.prev_cam.w > 0.5) {
        let px = min(hp * 2, vec2<i32>(ct.size.zw) - 1);
        let world = ct_pos(px).xyz + ct.cam.xyz;
        let clip = ct.prev_vp * vec4<f32>(world, 1.0);
        if (clip.w > 1e-4) {
            let uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
            let cur_uv = (vec2<f32>(hp) + 0.5) / vec2<f32>(dims);
            vel_px = length((uv - cur_uv) * vec2<f32>(dims));
            let f = uv * vec2<f32>(dims) - 0.5;
            let base = vec2<i32>(floor(f));
            let fr = f - floor(f);
            let expect = dot(world - ct.prev_cam.xyz, ct.prev_fwd.xyz);
            // `ao_fetch`'s depth test, a little tighter
            let z_tol = 0.03 * expect + 0.08;
            var wsum = 0.0;
            for (var k = 0; k < 4; k++) {
                let o = vec2<i32>(k & 1, k >> 1);
                let q = base + o;
                if (any(q < vec2<i32>(0)) || any(q >= dims)) {
                    continue;
                }
                let pg = textureLoad(ct_in_c, q, 0);
                if (pg.w < 0.0 || abs(pg.w - expect) > z_tol || dot(pg.xyz, g.xyz) < 0.85) {
                    continue;
                }
                let bw = select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1);
                hist = hist + textureLoad(ct_in_d, q, 0) * bw;
                wsum = wsum + bw;
            }
            if (wsum > 0.05) {
                hist = hist / wsum;
                has_hist = true;
            }
        }
    }
    if (!has_hist) {
        textureStore(ct_out_a, hp, vec4<f32>(cur.x, 1.0, 0.0, 0.0));
        return;
    }
    // A loose clamp (the samples are few a texel): what moved away or arrived shows at once.
    let lo = clamp(mean - 1.5 * sigma - 0.08, 0.0, 1.0);
    let hi = clamp(mean + 1.5 * sigma + 0.08, 0.0, 1.0);
    let clamped = clamp(hist.x, lo, hi);
    var prev_n = hist.y;
    if (abs(clamped - hist.x) > 0.12) {
        prev_n = min(prev_n, 2.0);
    }
    let cap = mix(ct.params.w, 4.0, smoothstep(1.0, 6.0, vel_px));
    let n_frames = min(prev_n + 1.0, max(cap, 1.0));
    let out_vis = clamp(mix(clamped, cur.x, 1.0 / n_frames), 0.0, 1.0);
    textureStore(ct_out_a, hp, vec4<f32>(out_vis, n_frames, 0.0, 0.0));
}

// ---------------------------------------------------------------------------
// Stage 3: edge-stopping a-trous (3 x 3 at steps 1 and 2); the last folds the result into
// the occlusion target.
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn ct_atrous(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ct.size.x || gid.y >= ct.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let last = ct_step.y == 1u;
    let g0 = textureLoad(ct_in_b, hp, 0);
    let c0 = textureLoad(ct_in_a, hp, 0);
    var vis = c0.x;
    if (g0.w >= 0.0) {
        let step = max(i32(ct_step.x), 1);
        let dims = vec2<i32>(ct.size.xy);
        let p0 = ct_rel(hp, g0.w);
        let kern = array<f32, 3>(0.25, 0.5, 0.25);
        // the plane's tolerance: a few cm close by, wider far off (the depth's step), per tap step
        let tol = min(0.25, max(0.01, g0.w * 0.02)) * f32(step);
        var sum = 0.0;
        var wsum = 0.0;
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let q = hp + vec2<i32>(dx, dy) * step;
                if (any(q < vec2<i32>(0)) || any(q >= dims)) {
                    continue;
                }
                let gq = textureLoad(ct_in_b, q, 0);
                if (gq.w < 0.0) {
                    continue;
                }
                let wn = pow(max(dot(g0.xyz, gq.xyz), 0.0), 32.0);
                let wp = exp(-abs(dot(ct_rel(q, gq.w) - p0, g0.xyz)) / tol);
                let w = kern[dx + 1] * kern[dy + 1] * wn * wp;
                sum = sum + textureLoad(ct_in_a, q, 0).x * w;
                wsum = wsum + w;
            }
        }
        if (wsum > 1e-6) {
            vis = sum / wsum;
        }
    }
    if (!last) {
        textureStore(ct_out_a, hp, vec4<f32>(vis, c0.y, c0.z, c0.w));
        return;
    }
    let gt = textureLoad(ct_gtao, hp, 0);
    var v = 1.0;
    if (g0.w >= 0.0) {
        let fade = 1.0 - smoothstep(ct.params.y, ct.params.z, g0.w);
        v = mix(1.0, max(pow(clamp(vis, 0.0, 1.0), ct.params.x), ct.params2.y), fade);
    }
    if (ct.params2.w > 1.5) {
        textureStore(ct_ao_out, hp, gt);
    } else if (ct.params2.w > 0.5) {
        textureStore(ct_ao_out, hp, vec4<f32>(gt.rgb, v));
    } else {
// sf:CONTACT_VISIBILITY+
        // (`--contact-visibility`) one visibility estimated twice, by the screen's gather and
        // by the traced near field: the lesser is kept, never their product, and the gathered
        // bounce keeps the share of it that is still open (eo-look contact.rs `fold`).
        let a = min(gt.a, v);
        textureStore(ct_ao_out, hp, vec4<f32>(gt.rgb * (a / max(gt.a, 1e-4)), a));
// sf:CONTACT_VISIBILITY-
        textureStore(ct_ao_out, hp, vec4<f32>(gt.rgb * v, gt.a * v));
// sf:end
    }
}
