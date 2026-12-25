// (`--lumen-haze`; lumen_haze/beams.rs) The sun's light in the near air, marched per texel of k x k
// render pixels (k is 2 up to 1080 lines; above, the image holds at most 540 lines). A froxel column is
// 8 pixels wide and the resolve spreads it over four: a beam narrower than that is gone. Here each
// texel marches its own view ray through the sun's shadow maps.
// The light per metre is `lf_sun_scatter`'s, the froxels' own: nothing about the amount changes.
// The froxels keep that light past LHZ_BM_END_M and hand it over from LHZ_BM_NEAR_M on, by weights
// that add to 1. Two parts, read by beams.rs.

// lhz:beams_fog
@group(0) @binding(22) var lhz_bm_depth: texture_depth_2d;
@group(0) @binding(23) var lhz_bm_raw_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(24) var lhz_bm_raw: texture_2d<f32>;
@group(0) @binding(25) var lhz_bm_hist: texture_2d<f32>;
@group(0) @binding(26) var lhz_bm_hist_out: texture_storage_2d<rgba16float, write>;

// Set by the march: `lf_sun_scatter` then gives all of its light.
var<private> lhz_bm_marching: bool;

// The froxels' share of the sun's light at view depth `vd` (`lhz.parts.x`: the march draws the rest).
fn lhz_bm_froxel(vd: f32) -> f32 {
    if (lhz_bm_marching || lhz.parts.x < .5) { return 1.; }
    return smoothstep(LHZ_BM_NEAR_M, LHZ_BM_END_M, vd);
}

// The scene's pixels that are drawn (the resolve's `rs_active_dims`).
fn lhz_bm_active() -> vec2u {
    var d = textureDimensions(lhz_bm_depth);
    if (look.wb[0].w > .5 && look.wb[1].w > .5) {
        d = clamp(vec2u(u32(look.wb[0].w + .5), u32(look.wb[1].w + .5)), vec2u(1u), d);
    }
    return d;
}

// Render pixels to a texel, each way (beams.rs `factor`), from the drawn lines.
fn lhz_bm_factor() -> u32 {
    return max(2u, (lhz_bm_active().y + LHZ_BM_LINES - 1u) / LHZ_BM_LINES);
}

// The image's size in texels this frame: the drawn pixels', inside what was made for the depth's size
// (beams.rs `image_size`).
fn lhz_bm_half() -> vec2u {
    let k = lhz_bm_factor();
    let depth = textureDimensions(lhz_bm_depth);
    var made = (depth + 1u) / 2u;
    if (depth.y > 2u * LHZ_BM_LINES) {
        made = vec2u((depth.x * LHZ_BM_LINES + depth.y - 1u) / depth.y + 1u, LHZ_BM_LINES);
    }
    return min((lhz_bm_active() + k - 1u) / k, made);
}

// The view ray (camera basis, depth 1) of the pixel `at`.
fn lhz_bm_view(at: vec2u, full: vec2u) -> vec3f {
    let uv = (vec2f(at) + .5) / vec2f(full);
    return vec3f((uv.x * 2. - 1.) * skyu.cluster.z * skyu.cluster.w, (1. - uv.y * 2.) * skyu.cluster.z, 1.);
}

// rgb the light, a the view depth it was marched to.
@compute @workgroup_size(8, 8, 1)
fn lhz_bm_march(@builtin(global_invocation_id) gid: vec3u) {
    if (any(gid.xy >= lhz_bm_half())) { return; }
    let full = lhz_bm_active();
    // of all the texel's k x k pixels: the nearest and the farthest surface in turn, as a
    // checkerboard, so both sides of an edge have a march of their own; equals keep the middle one
    let near_turn = ((gid.x + gid.y) & 1u) == 0u;
    let k = lhz_bm_factor();
    let mid = (k - 1u) / 2u;
    var at = min(gid.xy * k + mid, full - 1u);
    var d = textureLoad(lhz_bm_depth, at, 0);
    for (var i = 0u; i < k * k; i++) {
        if (i == mid * k + mid) { continue; }
        let q = min(gid.xy * k + vec2u(i % k, i / k), full - 1u);
        let dq = textureLoad(lhz_bm_depth, q, 0);
        if (select(dq < d, d < dq, near_turn)) { at = q; d = dq; }
    }
    let v = lhz_bm_view(at, full);
    let vlen = length(v);
    let dir = (skyu.cam_right.xyz * v.x + skyu.cam_up.xyz * v.y + skyu.cam_fwd.xyz) / vlen;
    var surface = 1e5;
    if (d > 0.) {
        let uv = (vec2f(at) + .5) / vec2f(full);
        let w = look.inv_view_proj * vec4f(uv.x * 2. - 1., 1. - uv.y * 2., d, 1.);
        surface = length(w.xyz / w.w);
    }
    let sea = sky_air_end(skyu.eye.y, dir.y, 1e9);
    if (sea < 1e8) { surface = min(surface, sea); }
    let near = skyu.cluster.x;
    let end = clamp(surface / vlen, near, LHZ_BM_END_M);

    let xi = fract(sky_ign(vec2f(gid.xy)) + f32(skyu.flags.y % 64u) * .618034);
    lhz_bm_marching = true;
    var light = vec3f(0.);
    var tr = 1.;
    var z0 = near;
    var di = vec3f(0.);
    for (var i = 0u; i < LHZ_BM_STEPS; i++) {
        // the medium once a few steps, the sun's shadow at every step
        if (i % LHZ_BM_MEDIUM_EVERY == 0u) {
            let um = min(f32(i) + .5 * f32(LHZ_BM_MEDIUM_EVERY), f32(LHZ_BM_STEPS)) / f32(LHZ_BM_STEPS);
            di = lf_density_info(lf_world(v, near + (end - near) * um * sqrt(um)));
        }
        let u = f32(i + 1u) / f32(LHZ_BM_STEPS);
        let z1 = near + (end - near) * u * sqrt(u);
        let z = mix(z0, z1, xi);
        let p = lf_world(v, z);
        let sigma = di.x + lhz_haze(p);
        let od = sigma * (z1 - z0) * vlen;
        let step_len = select((z1 - z0) * vlen, (1. - exp(-od)) / max(sigma, 1e-6), od > 1e-4);
        let share = 1. - smoothstep(LHZ_BM_NEAR_M, LHZ_BM_END_M, z);
        if (share > 0.) {
            light += lf_sun_scatter(p, z, dir, di.x, di.y, di.z) * (tr * step_len * share);
        }
        tr *= exp(-od);
        z0 = z1;
    }
    if (any(light != light) || any(light > vec3f(6e4))) { light = vec3f(0.); }
    textureStore(lhz_bm_raw_out, gid.xy, vec4f(light, end));
}

// A depth-aware 3 x 3 tent over this frame's marches, joined to the history: held only within
// LHZ_BM_CLIP of the neighbourhood's spread, so a pixel half in the sun settles at half.
@compute @workgroup_size(8, 8, 1)
fn lhz_bm_filter(@builtin(global_invocation_id) gid: vec3u) {
    let half = lhz_bm_half();
    if (any(gid.xy >= half)) { return; }
    let c = textureLoad(lhz_bm_raw, gid.xy, 0);
    var sum = vec3f(0.);
    var sum2 = vec3f(0.);
    var weight = 0.;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = clamp(vec2i(gid.xy) + vec2i(x, y), vec2i(0), vec2i(half) - 1);
            let s = textureLoad(lhz_bm_raw, q, 0);
            let w = f32((2 - abs(x)) * (2 - abs(y))) * exp(-abs(s.a - c.a) / (.05 * c.a + .25));
            sum += w * s.rgb;
            sum2 += w * s.rgb * s.rgb;
            weight += w;
        }
    }
    let mean = sum / weight;
    var res = mean;

    let full = lhz_bm_active();
    let k = lhz_bm_factor();
    let v = lhz_bm_view(min(gid.xy * k + (k - 1u) / 2u, full - 1u), full);
    // where the beams of this ray stand, near enough (INFERRED)
    let zr = .6 * c.a;
    let p = lf_world(v, zr);
    let clip = skyu.prev_vp * vec4f(p, 1.);
    if (skyu.taa.y > .5 && lf_state[1] + 1u == skyu.flags.y && lf_state[5] > 0u && clip.w > 1e-3) {
        let puv = vec2f(clip.x / clip.w * .5 + .5, .5 - clip.y / clip.w * .5);
        if (all(puv >= vec2f(0.)) && all(puv <= vec2f(1.))) {
            // the depth this surface had then
            let was = select(min(c.a + clip.w - zr, LHZ_BM_END_M), LHZ_BM_END_M, c.a >= LHZ_BM_END_M);
            // the history has the size it was drawn at: dynamic resolution changes it between frames
            let g = puv * vec2f(vec2u(lf_state[6], lf_state[7])) * lhz_bm_scale(lf_state[5]) - .5;
            let base = vec2i(floor(g));
            let f = g - floor(g);
            var hist = vec3f(0.);
            var held = 0.;
            for (var i = 0u; i < 4u; i++) {
                let o = vec2i(i32(i & 1u), i32(i >> 1u));
                let q = clamp(base + o, vec2i(0), vec2i(vec2u(lf_state[2], lf_state[3])) - 1);
                let h = textureLoad(lhz_bm_hist, q, 0);
                let t = select(1. - f, f, o == vec2i(1));
                let w = t.x * t.y * select(0., 1., abs(h.a - was) <= .1 * was + .5);
                hist += w * h.rgb;
                held += w;
            }
            if (held > 1e-3) {
                hist /= held;
                let spread = sqrt(max(sum2 / weight - mean * mean, vec3f(0.))) * LHZ_BM_CLIP;
                hist = clamp(hist, max(mean - spread, vec3f(0.)), mean + spread);
                // the forward lobe turns with the eye
                let turn = acos(clamp(dot(normalize(skyu.eye.xyz - p), normalize(skyu.prev_eye.xyz - p)), -1., 1.));
                res = mix(hist, mean, max(LHZ_BM_NEW_WEIGHT, turn / (turn + LHZ_BM_TURN_RAD)));
            }
        }
    }
    if (any(res != res)) { res = vec3f(0.); }
    textureStore(lhz_bm_hist_out, gid.xy, vec4f(res, c.a));
    let at = LHZ_BM_HEAD + 2u * (gid.y * half.x + gid.x);
    lf_state[at] = pack2x16float(res.rg);
    lf_state[at + 1u] = pack2x16float(vec2f(res.b, c.a));
}

// After both: the frame the image is of, and its size, for the resolve.
@compute @workgroup_size(1, 1, 1)
fn lhz_bm_stamp() {
    let half = lhz_bm_half();
    lf_state[1] = skyu.flags.y;
    lf_state[2] = half.x;
    lf_state[3] = half.y;
    lf_state[5] = lhz_bm_factor();
    let full = lhz_bm_active();
    lf_state[6] = full.x;
    lf_state[7] = full.y;
}

// lhz:beams_sky
// The marched light at a pixel (view distance `dist`, < 0 the sky, along the unit `ray`): the four
// texels round it, those marched to another depth counting little. Read from the lit fog's state
// buffer behind its first words. Everything is read and then chosen: no branch in the large shader.
fn rs_lhz_beams(uv: vec2f, dist: f32, ray: vec3f) -> vec3f {
    let drawn = lk_lx_on(LX_BIT_LIT_FOG) && rs_lit_fog_state[0] == skyu.flags.y && rs_lit_fog_state[1] == skyu.flags.y;
    let size = max(vec2u(rs_lit_fog_state[2], rs_lit_fog_state[3]), vec2u(1u));
    let z = select(min(dist * max(dot(ray, skyu.cam_fwd.xyz), 0.), LHZ_BM_END_M), LHZ_BM_END_M, dist < 0.);
    let g = uv * vec2f(rs_active_dims(textureDimensions(rs_hdr))) * lhz_bm_scale(max(rs_lit_fog_state[5], 1u)) - .5;
    let base = vec2i(floor(g));
    let f = g - floor(g);
    var sum = vec3f(0.);
    var weight = 0.;
    for (var i = 0u; i < 4u; i++) {
        let o = vec2i(i32(i & 1u), i32(i >> 1u));
        let q = vec2u(clamp(base + o, vec2i(0), vec2i(size) - 1));
        let at = LHZ_BM_HEAD + 2u * (q.y * size.x + q.x);
        let a = unpack2x16float(rs_lit_fog_state[at]);
        let b = unpack2x16float(rs_lit_fog_state[at + 1u]);
        let t = select(1. - f, f, o == vec2i(1));
        let w = (t.x * t.y + 1e-3) / (.01 + abs(b.y - z) / max(z, 1.));
        sum += w * vec3f(a, b.x);
        weight += w;
    }
    let l = sum / max(weight, 1e-6);
    return select(vec3f(0.), max(l, vec3f(0.)), drawn && all(l == l));
}
