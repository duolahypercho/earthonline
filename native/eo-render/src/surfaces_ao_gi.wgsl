// (`--screen-gi`, SF_SCREEN_GI; eo-look `screen_gi`) the occlusion pass as a
// visibility-bitmask gather (Therrien, Levesque and Gilet 2023) out to
// GI_RADIUS_M, blended into a reprojected history. Appended to
// surfaces_ao.wgsl (its bindings, `ao_pos`, `ao_arc`, the sun bounce) only
// when the feature is compiled in; `ao_gi_main` writes the raw + history
// blend to binding 3 (the pass's scratch target) and the view depth to
// binding 4, and surfaces_ao_gi_filter.wgsl filters it into the texture the
// lit shader reads. Same outputs as `ao_main`: rgb the bounce (hidden shares
// x the radiance that hides them), a the visible share through AO_INTENSITY.

@group(0) @binding(6) var gi_hist: texture_2d<f32>;
@group(0) @binding(7) var gi_hist_z: texture_2d<f32>;
@group(0) @binding(8) var gi_samp: sampler;
// Last frame's agent velocity (uv now - uv before; over 1000 on everything that stands still). Zero where
// none was ever drawn, and exactly zero is read as standing still.
@group(0) @binding(13) var gi_vel: texture_2d<f32>;
// This invocation's pixel on the screen, for `gi_history` and `gi_store`.
var<private> gi_uv_now: vec2f;
// A history weight for ground a moving thing just covered or shaded: about 3 frames instead of 10
// (at 50 km/h and 60 fps a car goes 2.3 m in 10 frames, and its contact shade trailed that far).
const GI_MOVER_WEIGHT: f32 = 0.35;
// Screen motion of its own, in full-resolution pixels, past which a velocity texel is a mover.
const GI_MOVER_PX: f32 = 2.0;

fn gi_vel_at(uv: vec2f) -> vec2f {
    let dims = vec2i(textureDimensions(gi_vel));
    return textureLoad(gi_vel, clamp(vec2i(uv * vec2f(dims)), vec2i(0), dims - 1), 0).xy;
}

fn gi_is_drawn(v: vec2f) -> bool {
    return abs(v.x) < 1000.0 && any(v != vec2f(0.0));
}

// Whether this is a still point with something that moves in the world within a metre of it on screen
// (mostly above it: a car stands over the ground it shades).
fn gi_ground_by_mover(world: vec3f) -> bool {
    let was = look.ao_vp * vec4f(world, 1.0);
    let up = look.ao_vp * vec4f(world + vec3f(0.0, 1.0, 0.0), 1.0);
    if (gi_is_drawn(gi_vel_at(gi_uv_now)) || was.w <= 1e-4 || up.w <= 1e-4) {
        return false;
    }
    let uv_was = vec2f(was.x / was.w * 0.5 + 0.5, 0.5 - was.y / was.w * 0.5);
    let full = vec2f(textureDimensions(ao_depth_in));
    let r = clamp(length((vec2f(up.x / up.w * 0.5 + 0.5, 0.5 - up.y / up.w * 0.5) - uv_was) * full), 8.0, 128.0);
    let cam_v = gi_uv_now - uv_was;
    let ring = array<vec2f, 8>(vec2f(0.0, -0.4), vec2f(0.0, -0.9), vec2f(0.0, -1.5), vec2f(-0.7, -0.6),
                               vec2f(0.7, -0.6), vec2f(-0.9, 0.0), vec2f(0.9, 0.0), vec2f(0.0, 0.4));
    for (var k = 0; k < 8; k++) {
        let v = gi_vel_at(gi_uv_now + ring[k] * r / full);
        if (gi_is_drawn(v) && length((v - cam_v) * full) > GI_MOVER_PX) {
            return true;
        }
    }
    return false;
}

// The cumulative cosine-weighted share of the slice from its side -1 edge
// (n - pi/2) to the angle h (eo-look `cumulative`; `lo` the side -1 arc,
// `inv_total` 1 / the slice's whole arc).
fn gi_cum(h: f32, n: f32, lo: f32, inv_total: f32) -> f32 {
    var c = lo + ao_arc(h, n);
    if (h <= 0.0) {
        c = lo - ao_arc(h, n);
    }
    return clamp(c * inv_total, 0.0, 1.0);
}

// The sectors between two cumulative coordinates (eo-look `sector_bits`).
fn gi_bits(u0: f32, u1: f32) -> u32 {
    let a = u32(clamp(round(min(u0, u1) * f32(GI_SECTORS)), 0.0, f32(GI_SECTORS)));
    let b = u32(clamp(round(max(u0, u1) * f32(GI_SECTORS)), 0.0, f32(GI_SECTORS)));
    if (b <= a) {
        return 0u;
    }
    let k = b - a;
    var m = 0xFFFFFFFFu;
    if (k < 32u) {
        m = (1u << k) - 1u;
    }
    return m << a;
}

fn gi_luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// Helper for 2D Interleaved Gradient Noise (Jimenez 2014): high-frequency spatial
// distribution that pairs cleanly with the 5x5 bilateral filter.
fn gi_ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// A sample's radiance as a bounce: under the base pass's ceiling, and by day
// at most a white diffuse surface's under the whole rig (eo-look `diffuse_cap`:
// a glint is light sent one way, not to the point). Under `--global-gi`
// (`SF_GLOBAL_GI`, engine-wide) or inside a sky-sealed interior volume (`iv_in`),
// preserve diffuse, sunlit facade, marble, neon, storefront, and backlit poster
// radiance 1:1 linearly up to an exposure-normalized `knee`, then compress
// smoothly with a C1 soft-shoulder (`knee + headroom`) and HDR bare-lamp/glint
// spike roll-off strictly above `3.5 * inv_exp` so vivid color bleeding stays
// rich across day, night, and interiors without fireflies.
fn gi_radiance(sp: vec2<i32>, dims: vec2<i32>, iv_in: bool, enclosure: f32) -> vec3<f32> {
    let raw = max(textureLoad(ao_hdr_in, clamp(sp, vec2<i32>(0), dims - 1), 0).rgb, vec3<f32>(0.0));
    if (SF_GLOBAL_GI || iv_in) {
        let inv_exp = 1.0 / max(lk_bounce_scale(), 0.25);
        let r_pk = max(raw.r, max(raw.g, raw.b));
        if (r_pk <= 1e-5) {
            return vec3<f32>(0.0);
        }
        let knee = select(1.15, mix(1.65, 1.15, enclosure), SF_GLOBAL_GI) * inv_exp;
        let headroom = select(1.30, mix(1.65, 1.30, enclosure), SF_GLOBAL_GI) * inv_exp; // C1 asymptote at knee + headroom
        var out_pk = r_pk;
        if (r_pk > knee) {
            let d = r_pk - knee;
            out_pk = knee + headroom * (d / (d + headroom));
        }
        let spike_damp = smoothstep(10.0 * inv_exp, 3.5 * inv_exp, r_pk);
        return raw * ((out_pk / r_pk) * mix(0.42, 1.0, spike_damp));
    }
    var rad = min(raw, vec3<f32>(AO_RADIANCE_CAP));
    let fill = gi_luma(look.hemi_sky.rgb) + gi_luma(look.hemi_ground.rgb) + gi_luma(look.ambient.rgb) + gi_luma(look.rim.rgb);
    // (no sun in the frame, an eye deep under the street: the lamps' cap, as at night)
    let day = select(0.0, lk_smooth(-0.05, 0.05, look.sun.y), any(look.key.rgb > vec3<f32>(0.0)));
    let cap = mix(AO_RADIANCE_CAP, GI_MAX_DIFFUSE_ALBEDO * (gi_luma(look.key.rgb) + fill) / LK_PI, day);
    let l = gi_luma(rad);
    if (l > cap) {
        rad = rad * (cap / l);
    }
    return rad;
}

// --gi-leak-guard. Sector coverage tells us which sample won a direction,
// but a thin partition can lie between the receiver and that donor. Test
// the open segment. View depth is harmonic along the projected line.
// Allow a pixel footprint for rounding on grazing surfaces.
fn gi_path_visibility(start_z: f32, end_z: f32, t: vec2f, depths: vec2f, footprint: f32) -> f32 {
    let ray_z = (start_z * end_z) / mix(vec2f(end_z), vec2f(start_z), t);
    let bias = max(vec2f(0.005), ray_z * footprint);
    let blocked = smoothstep(bias, 2.0 * bias, ray_z - depths);
    let valid = select(vec2f(0.0), blocked, depths > vec2f(0.0));
    return 1.0 - max(valid.x, valid.y);
}

fn gi_segment(px: vec2i, sp: vec2i, dims: vec2i, start_z: f32, end_z: f32) -> f32 {
    // Clamping would repeat a bright border over unknown solid angles.
    if (any(sp < vec2i(0)) || any(sp >= dims)) { return 0.0; }
    let span = vec2f(sp - px);
    let len2 = dot(span, span);
    if (len2 < 4.0) { return 1.0; }
    let step_px = vec2i(round(span / 3.0));
    let t = dot(vec2f(step_px), span) / len2;
    let a = ao_pos(px + step_px, dims);
    let b = ao_pos(sp - step_px, dims);
    let z = vec2f(dot(a.xyz, look.cam_fwd.xyz), dot(b.xyz, look.cam_fwd.xyz));
    return gi_path_visibility(start_z, end_z, vec2f(t, 1.0 - t),
        select(vec2f(0.0), z, vec2f(a.w, b.w) > vec2f(0.0)), look.ao_params.y);
}

// The donor still occupies its sectors even when a partition blocks
// all of its light. Only the HDR fetch and radiance calculation can go.
fn gi_donor(px: vec2i, sp: vec2i, dims: vec2i, start_z: f32, point: vec3f, iv_in: bool, enclosure: f32) -> vec3f {
    var visibility = 1.0;
    if (transport_enabled(32u)) {
        visibility = gi_segment(px, sp, dims, start_z, dot(point, look.cam_fwd.xyz));
        if (transport_fast() && visibility == 0.0) { return vec3f(0.0); }
    }
    return gi_radiance(sp, dims, iv_in, enclosure) * visibility;
}

// --gi-stability. Half-res texel i records full pixel 2*i. Its centre lies
// a quarter of a half-res texel before the usual bilinear convention.
// Without correction the feedback drifts even with a static camera.
fn gi_history_position(uv: vec2f, full_dims: vec2f) -> vec2f {
    return (uv * full_dims - 0.5) * 0.5;
}

fn gi_history_weights(f: vec2f, z: vec4f, expect: f32) -> vec4f {
    let w = vec4f(1.0 - f.x, f.x, 1.0 - f.x, f.x) *
            vec4f(1.0 - f.y, 1.0 - f.y, f.y, f.y);
    let tol = GI_FILTER_PLANE_M + GI_FILTER_PLANE_REL * expect;
    let error = abs(z - expect);
    // On the same plane every support factor is exactly one. Keep the
    // full-precision blend below even here to avoid a subtexel drift.
    if (transport_fast() && all((z > vec4f(0.0)) & (error <= vec4f(tol)))) { return w; }
    let support = vec4f(1.0) - smoothstep(vec4f(tol), vec4f(2.0 * tol), error);
    return select(vec4f(0.0), w * support, z > vec4f(0.0));
}

fn gi_history_size() -> vec2f {
// sf:DRS-
    return vec2f(textureDimensions(ao_depth_in));
// sf:DRS+
    return 2.0 * vec2f(drs_ao_dims(textureDimensions(gi_hist_z)));
// sf:end
}

fn gi_stable_history(uv: vec2f, expect: f32) -> vec4f {
    let full_dims = gi_history_size();
    let dims = max(vec2i(full_dims * 0.5), vec2i(1));
    let p = gi_history_position(uv, full_dims);
    let i = vec2i(floor(p));
    let lo = clamp(i, vec2i(0), dims - 1);
    let hi = clamp(i + 1, vec2i(0), dims - 1);
    let b = vec2i(hi.x, lo.y);
    let c = vec2i(lo.x, hi.y);
    let z = vec4f(textureLoad(gi_hist_z, lo, 0).r, textureLoad(gi_hist_z, b, 0).r,
                  textureLoad(gi_hist_z, c, 0).r, textureLoad(gi_hist_z, hi, 0).r);
    let w = gi_history_weights(fract(p), z, expect);
    let total = dot(w, vec4f(1.0));
    // A weak match across a silhouette must not seed ten frames of history
    // on newly visible geometry.
    if (total < 0.25) { return vec4f(0.0, 0.0, 0.0, -1.0); }
    return (w.x * textureLoad(gi_hist, lo, 0) + w.y * textureLoad(gi_hist, b, 0)
          + w.z * textureLoad(gi_hist, c, 0) + w.w * textureLoad(gi_hist, hi, 0)) / total;
}

// The history at a camera-relative point: the previous result reprojected
// with the camera it was made with (look.ao_vp), refused where the depth it
// recorded is not this surface's (as `ao_fetch`). w < 0: none.
fn gi_history(world: vec3<f32>) -> vec4<f32> {
    let none = vec4<f32>(0.0, 0.0, 0.0, -1.0);
    if (look.ao_params.x < 0.5) {
        return none;
    }
    let clip = look.ao_vp * vec4<f32>(world, 1.0);
    if (clip.w <= 1e-4) {
        return none;
    }
    var uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
    var at = world;
    // A drawn car or walker: its history is where its own velocity says, not where the camera's motion puts a
    // still point. Its depth then is taken as this frame's (right for a followed car; a fast passing one is refused).
    let v = gi_vel_at(gi_uv_now);
    if (gi_is_drawn(v)) {
        uv = gi_uv_now - v;
        at = look.ao_cam.xyz + (world - look.cam_pos.xyz);
    }
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
        return none;
    }
    if (transport_enabled(1024u)) {
        return gi_stable_history(uv, dot(at - look.ao_cam.xyz, look.ao_fwd.xyz));
    }
// sf:GI_VISIBILITY&!DRS+
    let expect = dot(at - look.ao_cam.xyz, look.ao_fwd.xyz);
    return gi_visible_bilinear(uv, expect, 0.04 * expect + 0.12, gi_hist, gi_hist_z, gi_samp);
// sf:GI_VISIBILITY&DRS+
    let expect = dot(at - look.ao_cam.xyz, look.ao_fwd.xyz);
    let alloc_d = textureDimensions(gi_hist_z);
    let active_f = vec2<f32>(drs_ao_dims(alloc_d));
    let alloc_f = max(vec2<f32>(alloc_d), vec2<f32>(1.0));
    let uv_c = min(drs_clamp_uv(uv, active_f, alloc_f), max(active_f - vec2<f32>(0.501), vec2<f32>(0.0)) / alloc_f);
    return gi_visible_bilinear(uv_c, expect, 0.04 * expect + 0.12, gi_hist, gi_hist_z, gi_samp);
// sf:!GI_VISIBILITY&!DRS+
    let dims = vec2<i32>(textureDimensions(gi_hist_z));
    let tp = clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), dims - 1);
    let z = textureLoad(gi_hist_z, tp, 0).r;
    let expect = dot(at - look.ao_cam.xyz, look.ao_fwd.xyz);
    if (z < 0.0 || abs(z - expect) > 0.04 * expect + 0.12) {
        return none;
    }
    return textureSampleLevel(gi_hist, gi_samp, uv, 0.0);
// sf:!GI_VISIBILITY&DRS+
    let alloc_d = textureDimensions(gi_hist_z);
    let dims = drs_ao_dims(alloc_d);
    let tp = clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), dims - 1);
    let z = textureLoad(gi_hist_z, tp, 0).r;
    let expect = dot(at - look.ao_cam.xyz, look.ao_fwd.xyz);
    if (z < 0.0 || abs(z - expect) > 0.04 * expect + 0.12) {
        return none;
    }
    let uv_c = drs_clamp_uv(uv, vec2<f32>(dims), vec2<f32>(alloc_d));
    return textureSampleLevel(gi_hist, gi_samp, uv_c, 0.0);
// sf:end
}

// The frame's estimate into the history. A frame's own visibility may lie past
// 0..1 (one slice weighted against two: the frames' mean is the weighted
// mean); kept so in the mean, clamped where there is no history to average it.
// sf:CANOPY_LIGHT+
// (`--canopy-light`, canopy.rs) the share of the sky the crowns over the point hide, set at
// the gather's end and taken after the history (`gi_store`).
var<private> gi_cn_share: f32 = 0.0;
// sf:end
fn gi_store(hp: vec2<i32>, raw: vec4<f32>, world: vec3<f32>) {
    let h = gi_history(world);
    var o = vec4<f32>(raw.rgb, clamp(raw.a, 0.0, 1.0));
    if (h.w >= 0.0) {
        o = mix(h, raw, GI_HISTORY_WEIGHT);
        if (gi_ground_by_mover(world)) { o = mix(h, raw, GI_MOVER_WEIGHT); }
    }
// sf:CANOPY_LIGHT+
    // (`--canopy-light`) the crowns' cap on the mean, not on the frame's own estimate: a
    // frame's visibility past 1 (above) capped every frame took the open ground's mean under
    // 1 everywhere, crowns or none (light w2r1: Mission & 3rd's shaded road 0.17 stop darker
    // where the crowns' map is 0). Only where a crown hides some sky.
    if (gi_cn_share > 0.0) {
        o.a = min(o.a, 1.0 - gi_cn_share);
    }
// sf:end
    textureStore(ao_out, hp, o);
}

@compute @workgroup_size(8, 8)
fn ao_gi_main(@builtin(global_invocation_id) gid: vec3<u32>) {
// sf:DRS-
    let half_dims = vec2<i32>(textureDimensions(ao_out));
    let hp = vec2<i32>(gid.xy);
    if (hp.x >= half_dims.x || hp.y >= half_dims.y) {
        return;
    }
    let dims = vec2<i32>(textureDimensions(ao_depth_in));
// sf:DRS+
    let dims = drs_active_dims(textureDimensions(ao_depth_in));
    let half_dims = min(max(dims / 2, vec2<i32>(1)), vec2<i32>(textureDimensions(ao_out)));
    let hp = vec2<i32>(gid.xy);
    if (hp.x >= half_dims.x || hp.y >= half_dims.y) {
        return;
    }
// sf:end
    let px = hp * 2;
    gi_uv_now = (vec2<f32>(px) + 0.5) / vec2<f32>(dims);
    let c = ao_pos(px, dims);
    let fwd = look.cam_fwd.xyz;
    if (c.w <= 0.0) {
        textureStore(ao_out, hp, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(ao_zout, hp, vec4<f32>(-1.0));
        return;
    }
    let P = c.xyz;
    let world = P + look.cam_pos.xyz;
    let vd = dot(P, fwd);
    textureStore(ao_zout, hp, vec4<f32>(vd));
    // (`--no-underground-cull`, bit 5) inside an enclosed baked station on the legacy path
    // (`--no-interior-volumes`): zero station pixels read `lk_ao` (only `lk_ao_z` is read
    // by `sky_ssr`), so skip the GI gather. When `interior_volumes` is active
    // (`look.lx[21].w > 0.5`), full recursive multi-bounce SSGI + micro-GTAO runs underground.
    if ((u32(look.ao_params.w + 0.5) & 32u) != 0u && look.lx[21].w < 0.5) {
        textureStore(ao_out, hp, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    // Normal from the depth neighbours, the smaller step on each axis (at the
    // frame's edge the clamped neighbour is the point itself: the other one;
    // a NaN here would live on in the history and spread through it).
    let r = ao_pos(px + vec2<i32>(1, 0), dims).xyz - P;
    let l = P - ao_pos(px - vec2<i32>(1, 0), dims).xyz;
    let d = ao_pos(px + vec2<i32>(0, 1), dims).xyz - P;
    let u = P - ao_pos(px - vec2<i32>(0, 1), dims).xyz;
    let dx = select(l, r, (dot(r, r) < dot(l, l) && dot(r, r) > 1e-12) || dot(l, l) <= 1e-12);
    let dy = select(u, d, (dot(d, d) < dot(u, u) && dot(d, d) > 1e-12) || dot(u, u) <= 1e-12);
    let V = normalize(-P);
    let cn = cross(dy, dx);
    var N = V;
    if (dot(cn, cn) > 1e-20) {
        N = normalize(cn);
    }
    if (dot(N, V) < 0.0) {
        N = -N;
    }
    let right = normalize(cross(fwd, vec3<f32>(0.0, 1.0, 0.0)));
    let up = cross(right, fwd);
    let focal = 1.0 / look.ao_params.y;
    var gi_iv_in = false;
    var gi_micro = false;
    var gi_tan_bias = 0.03;
    var gi_macro_reach = 0.0;
    var gi_macro_vis = 0.0;
    var gi_sun_seal = 0.0;
    var gi_iv_seal_sky = 0.0;
    var gi_iv_weight = 0.0;
// sf:INTERIOR_VOLUMES_ALL+
    let gi_iv = iv_eval(world);
    gi_iv_in = gi_iv.weight > 0.05;
    gi_sun_seal = gi_iv.seal_sun;
    gi_iv_seal_sky = gi_iv.seal_sky;
    gi_iv_weight = gi_iv.weight;
    let gi_micro_reach_m = select(select(10.0, 14.0, SF_STATION_PATINA && world.y < 1.8), 14.0, SF_GLOBAL_GI);
    gi_micro = vd < gi_micro_reach_m && gi_iv_in && (gi_iv.flags & IV_MICRO_AO) != 0u;
    if (gi_micro) {
        gi_tan_bias = mix(0.004, 0.03, smoothstep(0.5, 8.0, vd));
        gi_macro_reach = min(0.45 * focal / max(vd, 0.1), 42.0);
    }
// sf:end
    var gi_sm_in = false;
// sf:INTERIOR_PBR+
    if (SF_GLOBAL_GI) {
        gi_sm_in = ao_sm_inside(world);
    }
// sf:end
    var gi_enclosure = 0.0;
    if (SF_GLOBAL_GI) {
        // Continuous physical enclosure in [0..1]: sealed interiors -> 1.0,
        // dusk/night neon streets -> ~0.65, bright sunlit outdoor canyons -> 0.0.
        let night_f = 1.0 - smoothstep(-0.04, 0.08, look.sun.y);
        var iv_enc = clamp(max(gi_iv_seal_sky, gi_iv_weight * 0.85), 0.0, 1.0);
        if (gi_sm_in) {
            iv_enc = max(iv_enc, 0.92);
        }
        gi_enclosure = clamp(max(iv_enc, night_f * 0.65), 0.0, 1.0);
    }
    let gi_hi_budget = select(gi_iv_in, gi_iv_in || gi_enclosure > 0.70, SF_GLOBAL_GI);
    let gi_radius_m = select(select(GI_RADIUS_M, 9.5, gi_iv_in), mix(7.0, 9.5, gi_enclosure), SF_GLOBAL_GI);
    let gi_thick_m = select(select(GI_THICKNESS_M, 0.38, gi_iv_in), mix(GI_THICKNESS_M, 0.38, gi_enclosure), SF_GLOBAL_GI);
    let reach = min(gi_radius_m * focal / max(vd, 0.1), GI_MAX_REACH_SHARE * f32(dims.y));
    var sun_b = vec3<f32>(0.0);
    if (SF_SUN_BOUNCE && gi_sun_seal < 0.999) {
        let sn = fract(52.9829189 * fract(dot(vec2<f32>(hp) + look.post2.w * 5.588238, vec2<f32>(0.00583715, 0.06711056))));
        // the sun bounce leaves the gather's reach to it as it leaves the 4 m search its own
        sb_near_m = gi_radius_m;
        sb_samples = SB_SAMPLES_WITH_HISTORY; // (the history's mean takes the rest)
        sun_b = ao_sun_bounce(world, N, sn * 2.0 * LK_PI, fract(sn * 11.7 + 0.61), reach >= 2.0) * (1.0 - gi_sun_seal);
    }
    if (reach < 2.0) {
        gi_store(hp, vec4<f32>(sun_b, 1.0), world);
        return;
    }
    let fi = look.post2.w;
    let noise_out = fract(52.9829189 * fract(dot(vec2<f32>(hp) + fi * 5.588238, vec2<f32>(0.06711056, 0.00583715))));
    // Decorrelate slice angle (`phi`), radial step jitter, and reach fade across orthogonal IGN
    // fields + Weyl/R2 temporal sequences globally under `--global-gi` (and indoors) so compact
    // bright sources (neon, storefronts, sunlit edges, posters, Exit signs) never lock radial
    // step phase to bearing.
    let hp_f = vec2<f32>(hp);
    let gi_decorr = SF_GLOBAL_GI || gi_iv_in;
    let noise = select(noise_out, fract(gi_ign(hp_f) + fi * 0.61803399), gi_decorr);
    let jitter_base = select(fract(noise_out * 7.13 + 0.37), fract(gi_ign(hp_f.yx + vec2<f32>(17.0, 31.0)) + fi * 0.75487767), gi_decorr);
    let fade_base = select(fract(noise_out * 3.61 + 0.73), fract(gi_ign(vec2<f32>(hp_f.x + hp_f.y, hp_f.x - hp_f.y) + vec2<f32>(29.0, 11.0)) + fi * 0.56984029), gi_decorr);
    let gi_slices = select(i32(GI_SLICES), 2, gi_hi_budget);
    let gi_steps = select(i32(GI_STEPS), 14, gi_hi_budget);
    let skip_repeats = transport_fast() && transport_enabled(32u);
    // (`--game-cinematic`) Scale near-field horizon tangent bias smoothly down to 5 mm up close
    // so stair tread-riser coves, curb toes, and cheek-wall joints resolve crisp contact AO.
    // (`--photoreal`) 4 mm..30 mm over 1.5..16 m instead: tyre, shoe, kerb and arch-base contact crevices.
    // It takes precedence over the game-cinematic term; an interior micro-AO bias (`gi_micro`) that is
    // finer still is kept.
    if (SF_PHOTOREAL) {
        gi_tan_bias = min(gi_tan_bias, mix(0.004, 0.03, smoothstep(1.5, 16.0, vd)));
    } else if (SF_GAME_CINEMATIC) {
        gi_tan_bias = min(gi_tan_bias, mix(0.005, 0.03, smoothstep(1.5, 22.0, vd)));
    }
    var vis = 0.0;
    var bounce = vec3<f32>(0.0);
    var norm = 0.0;
    for (var s = 0; s < gi_slices; s = s + 1) {
        let phi = (f32(s) + noise) * (LK_PI / f32(gi_slices));
        let dir = vec2<f32>(cos(phi), sin(phi));
        let D = normalize(right * dir.x - up * dir.y);
        let ortho = D - V * dot(D, V);
        let axis = normalize(cross(ortho, V));
        let pn = N - axis * dot(N, axis);
        let plen = length(pn);
        if (plen < 1e-4) {
            continue;
        }
        let cos_n = clamp(dot(pn / plen, V), -1.0, 1.0);
        let n = sign(dot(ortho, pn)) * acos(cos_n);
        let lo = ao_arc(n - 0.5 * LK_PI, n);
        let total = lo + ao_arc(n + 0.5 * LK_PI, n);
        if (total < 1e-5) {
            continue;
        }
        let inv_total = 1.0 / total;
        var mask = 0u;
        var slice_b = vec3<f32>(0.0);
        var slice_mvis = 0.0;
        for (var side = 0; side < 2; side = side + 1) {
            let sg = select(-1.0, 1.0, side == 1);
            let ss_id = f32(s * 2 + side);
            let jitter = select(jitter_base, fract(jitter_base + 0.56984029 * ss_id), gi_decorr);
            let fade_rnd = select(fade_base, fract(fade_base + 0.73205081 * ss_id), gi_decorr);
            var previous = px;
            for (var j = 0; j < gi_steps; j = j + 1) {
                let t = (f32(j) + jitter) / f32(gi_steps);
                let t_rad = select(t * t, t * (0.12 + 0.88 * t), gi_decorr);
                let off = dir * sg * (t_rad * reach + 1.0);
                let sp = px + vec2<i32>(round(off));
                // At short reach several steps round to one texel. The
                // fade draw is per side, so a repeat always fails the
                // same test or covers sectors already in the mask.
                if (skip_repeats && all(sp == previous)) { continue; }
                previous = sp;
                let S = ao_pos(sp, dims);
                if (S.w <= 0.0) {
                    continue;
                }
                let delta = S.xyz - P;
                let dist = length(delta);
                if (dist < 1e-3) {
                    continue;
                }
                // coplanar detail (paint, a kerb lip seen edge-on) is not an occluder.
                if (dot(delta, N) < gi_tan_bias) {
                    continue;
                }
                // the reach fades out (1 - d^2 / R^2 of the samples count, chosen per pixel and frame).
                if (1.0 - (dist * dist) / (gi_radius_m * gi_radius_m) <= fade_rnd) {
                    continue;
                }
                // the sample's front, and its back `thickness` further from the eye.
                let sd = length(S.xyz);
                let thick = max(gi_thick_m + GI_THICKNESS_PER_M * sd, GI_THICKNESS_SHARE * dist);
                let back = S.xyz * (1.0 + thick / max(sd, 1e-3)) - P;
                let hf = sg * acos(clamp(dot(delta / dist, V), -1.0, 1.0));
                let hb = sg * acos(clamp(dot(normalize(back), V), -1.0, 1.0));
                let lim0 = n - 0.5 * LK_PI;
                let lim1 = n + 0.5 * LK_PI;
                let bits = gi_bits(gi_cum(clamp(hf, lim0, lim1), n, lo, inv_total), gi_cum(clamp(hb, lim0, lim1), n, lo, inv_total));
                let fresh = bits & ~mask;
                if (fresh != 0u) {
                    var s_rad = gi_donor(px, sp, dims, vd, S.xyz, gi_iv_in, gi_enclosure);
                    if (SF_LANDMARK_ACCESS && deck_in_player(S.xyz + look.cam_pos.xyz)) {
                        s_rad = vec3<f32>(0.0);
                    }
                    slice_b = slice_b + (f32(countOneBits(fresh)) / f32(GI_SECTORS)) * s_rad;
                    mask = mask | bits;
                }
            }
            if (gi_micro && gi_macro_reach >= 2.0) {
                var hm = n + sg * 0.5 * LK_PI;
                let m_open = hm;
                for (var mj = 0; mj < 4; mj = mj + 1) {
                    let mt = (f32(mj) + jitter) / 4.0;
                    let moff = dir * sg * (mt * mt * gi_macro_reach + 1.0);
                    let msp = px + vec2<i32>(round(moff));
                    let mS = ao_pos(msp, dims);
                    if (mS.w <= 0.0) {
                        continue;
                    }
                    let mdelta = mS.xyz - P;
                    let mdist = length(mdelta);
                    if (mdist < 1e-3 || dot(mdelta, N) < gi_tan_bias) {
                        continue;
                    }
                    let mq = (mdist * mdist) / (0.45 * 0.45);
                    let mfall = clamp(1.0 - mq, 0.0, 1.0);
                    if (mfall <= 0.0) {
                        continue;
                    }
                    let mcs = dot(mdelta / mdist, V);
                    let mang = sg * acos(clamp(mcs, -1.0, 1.0));
                    let mcand = mix(m_open, mang, mfall);
                    let mtighter = select(mcand > hm, mcand < hm, side == 1);
                    if (mtighter) {
                        hm = clamp(mcand, n - 0.5 * LK_PI, n + 0.5 * LK_PI);
                    }
                }
                slice_mvis = slice_mvis + ao_arc(hm, n);
            }
        }
        let slice_vis = 1.0 - f32(countOneBits(mask)) / f32(GI_SECTORS);
        vis = vis + plen * total * slice_vis;
        if (gi_micro && gi_macro_reach >= 2.0) {
            gi_macro_vis = gi_macro_vis + plen * slice_mvis;
        }
        bounce = bounce + plen * total * slice_b;
        norm = norm + plen * total;
    }
    // One slice a frame (GI_SLICES 1): its weight against the mean of its own and
    // the orthogonal slice's (each plen x its arc, the geometry alone: no samples),
    // so the frames' mean is the two-slice weighted mean, not the slices' plain mean
    // (which overweighted the slices a grazing surface's normal barely projects into).
    if (gi_slices == 1 && norm > 1e-4) {
        norm = 0.5 * (norm + gi_slice_weight((noise + 0.5) * LK_PI, right, up, V, N));
    }
    if (norm > 1e-4) {
        vis = vis / norm;
        if (gi_micro && gi_macro_reach >= 2.0) {
            var mv = clamp(gi_macro_vis / norm, 0.0, 1.0);
            var mw = 1.0 - smoothstep(4.0, 10.0, vd);
            if (SF_GLOBAL_GI) {
                mv = pow(mv, mix(1.0, 1.38, gi_enclosure));
                mw = 1.0 - smoothstep(mix(4.0, 5.5, gi_enclosure), mix(10.0, 14.0, gi_enclosure), vd);
            } else if (SF_STATION_PATINA && world.y < 1.8) {
                mv = pow(mv, 1.38);
                mw = 1.0 - smoothstep(5.5, 14.0, vd);
            }
            vis = min(vis, mix(1.0, mv, mw));
        }
        bounce = bounce / norm;
        if (SF_GLOBAL_GI) {
            // Continuous screen-space back-hemisphere compensation across the whole city:
            // guarantees unconditional recursive multi-bounce convergence (`1.62 * 0.5 * 0.80 = 0.648 < 0.70`)
            // so white walls/marble never diverge while sunlit canyons, night neon streets, and
            // enclosed interiors share one energy-conserving bounce equation.
            bounce = bounce * mix(1.18, 1.62, gi_enclosure);
        } else if (gi_iv_in && SF_STATION_PATINA) {
            // Compensate screen-space back-hemisphere truncation indoors while guaranteeing
            // unconditional recursive multi-bounce convergence (`1.65 * 0.5 * 0.76 = 0.627 < 0.70`).
            bounce = bounce * 1.65;
        }
    } else {
        vis = 1.0;
    }
    if (SF_PHOTOREAL) {
        // (`--photoreal`) a stronger contact occlusion, deeper under overcast
        let ph_ov = clamp(look.wx.x, 0.0, 1.0);
        let ao_int = min(AO_INTENSITY * mix(1.18, 1.36, ph_ov), 1.55);
        vis = pow(clamp(1.0 - ao_int * (1.0 - vis), 0.0, 1.0), mix(1.12, 1.55, ph_ov));
    } else {
        vis = 1.0 - AO_INTENSITY * (1.0 - vis);
    }
// sf:CANOPY_LIGHT+
    // (`--canopy-light`, canopy.rs) the crowns over the point, as in `ao_main`: their scattered
    // light into the frame's bounce, their hidden sky onto the history's mean (`gi_store`).
    let cn_over = ao_canopy(world, N);
    gi_cn_share = cn_over.w;
    sun_b = sun_b + cn_over.rgb;
// sf:end
    gi_store(hp, vec4<f32>(bounce + sun_b, vis), world);
}

// A slice's weight in the gather's mean (plen x its whole cosine-weighted arc), from its angle alone.
fn gi_slice_weight(phi: f32, right: vec3<f32>, up: vec3<f32>, V: vec3<f32>, N: vec3<f32>) -> f32 {
    let D = normalize(right * cos(phi) - up * sin(phi));
    let ortho = D - V * dot(D, V);
    let axis = normalize(cross(ortho, V));
    let pn = N - axis * dot(N, axis);
    let plen = length(pn);
    if (plen < 1e-4) {
        return 0.0;
    }
    let n = sign(dot(ortho, pn)) * acos(clamp(dot(pn / plen, V), -1.0, 1.0));
    return plen * (ao_arc(n - 0.5 * LK_PI, n) + ao_arc(n + 0.5 * LK_PI, n));
}
