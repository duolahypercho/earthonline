// Primary hardware ray-traced sun shadows (`--rt-shadows`, rt_shadow.rs):
// three compute stages at half the output's resolution on the city's opaque
// depth and geometric normal G-buffer (rt_composite.rs), composited in the
// same frame as an exact energy-preserving delta `fade * k.rgb * (vis_rt - k.a)`.
// rt_scene.rs `module_source` prepends `enable wgpu_ray_query;`,
// `look_common_source()`, street constants, and `rt_scene.wgsl` (group 0,
// providing `look`, `rt_acc`, `rt_basis`, and `rt_sun_visibility`).
//
//  * `rs_trace`: reconstructs world position from depth + normal from `GSlot::N`,
//    early-outs on sky (`gn.a < 0.25`), backfacing surfaces, night, and beyond
//    `fade_end_m`. Traces 1 IGN-stratified R2-jittered hardware ray across the
//    physical 0.5334 deg solar disc via `rt_sun_visibility_primary` (opaque
//    buildings/glass, vehicles, pedestrians, street props, tree trunks, every
//    drawn crown's alpha-tested leaf cards (rt_leaf.rs), plus a `foliage_hit`
//    flag when crossing the coarse stand-in of a crown without cards so
//    `rt_composite` hands that texel to CSM's alpha-tested lacy leaf shadow).
//  * `rs_temporal`: camera reprojection with depth/normal rejection, screen-space
//    velocity & close-blocker adaptive history cap, and tight 3x3 neighborhood
//    variance clamping (1.5 sigma intersected with [min, max]) so moving cars
//    and pedestrians leave zero ghost shadow trails.
//  * `rs_atrous`: 2-pass edge-aware bilateral filter (steps 1 and 2) whose reach
//    scales with physical blocker penumbra width (`blocker_dist * tan(0.5334 deg / 2)`),
//    preserving razor-sharp contact shadows under tires/feet/poles/hydrants
//    while smoothing distant building penumbrae.

struct RtShad {
    // xyz the eye, w the frame index (exact in f32 up to 2^23)
    cam: vec4<f32>,
    // xyz camera forward, w shadow ray reach (m)
    fwd: vec4<f32>,
    // previous frame world -> clip matrix
    prev_vp: mat4x4<f32>,
    // xyz previous eye, w 1.0 when previous history is usable
    prev_cam: vec4<f32>,
    // xyz previous forward, w spare
    prev_fwd: vec4<f32>,
    // x origin normal offset (m), y per metre of view depth,
    // z tan(sun_diameter / 2), w max temporal history frames
    params: vec4<f32>,
    // x fade start (m), y fade end (m), z weight, w debug
    limits: vec4<f32>,
    // xy half-resolution size, zw full-resolution size
    size: vec4<u32>,
    // (`--sun-footprint`, sun_rule.rs) x on, y sharp width (pixels), z clear-air extinction (/m)
    rule: vec4<f32>,
};

@group(1) @binding(0) var<uniform> rs: RtShad;
@group(1) @binding(1) var rs_depth: texture_depth_2d;
@group(1) @binding(2) var rs_gb_n: texture_2d<f32>;

// Stage-local targets (group 2):
//  * trace:    out_a (4: cur rgba16f), out_b (5: g rgba32f)
//  * temporal: in_a (0: cur), in_b (1: g), in_c (2: prev_g), in_d (3: prev_hist),
//              in_e (8: prev_mom), out_a (4: hist rgba16f), out_m (9: mom rgba16f)
//  * atrous:   in_a (0: src), in_b (1: g), out_a (4: dst rgba16f),
//              out_c (6: z r32f), step (7: u32x4 uniform)
@group(2) @binding(0) var rs_in_a: texture_2d<f32>;
@group(2) @binding(1) var rs_in_b: texture_2d<f32>;
@group(2) @binding(2) var rs_in_c: texture_2d<f32>;
@group(2) @binding(3) var rs_in_d: texture_2d<f32>;
@group(2) @binding(4) var rs_out_a: texture_storage_2d<rgba16float, write>;
@group(2) @binding(5) var rs_out_b: texture_storage_2d<rgba32float, write>;
@group(2) @binding(6) var rs_out_c: texture_storage_2d<r32float, write>;
@group(2) @binding(7) var<uniform> rs_step: vec4<u32>;
@group(2) @binding(8) var rs_in_e: texture_2d<f32>;
@group(2) @binding(9) var rs_out_m: texture_storage_2d<rgba16float, write>;

const RS_NONE: f32 = -1.0;

// sf:INTERIOR_PBR+
// (`--interior-pbr`) Satisfies `rt_scene.wgsl::rt_hit_light` when compiled into this module.
const RT_PASS_GI: bool = false;
// sf:end

fn rs_pos(px: vec2<i32>) -> vec4<f32> {
    let dims = vec2<i32>(rs.size.zw);
    let p = clamp(px, vec2<i32>(0), dims - 1);
    let d = textureLoad(rs_depth, p, 0);
    let uv = (vec2<f32>(p) + 0.5) / vec2<f32>(dims);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let w = look.inv_view_proj * ndc;
    return lk_rt_receiver(w.xyz / w.w, d, rs.limits.y);
}

fn rs_ray_rel(hp: vec2<i32>, vd: f32) -> vec3<f32> {
    let dims = vec2<f32>(rs.size.zw);
    let uv = (vec2<f32>(hp * 2) + 0.5) / dims;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0);
    let w = look.inv_view_proj * ndc;
    let dir = w.xyz / w.w;
    return dir * (vd / max(dot(dir, rs.fwd.xyz), 1e-6));
}

fn rs_fixed() -> bool {
    return rs.rule.x > 0.5;
}

// How far the ray starts off the surface (m). Under `--sun-footprint` the share that grows
// with distance is at most half a pixel, so a long lens keeps its eaves and sills.
fn rs_lift(vd: f32, graz: f32) -> f32 {
    var grow = rs.params.y * vd;
    var lean = 0.015 * graz * (1.0 + 0.01 * vd);
    if (rs_fixed()) {
        grow = min(grow, max(0.5 * vd * look.ao_params.y, 0.0003 * vd));
        lean = 0.015 * graz;
    }
    return min(rs.params.x, max(0.004, vd * 0.0018)) + grow + lean;
}

// ---------------------------------------------------------------------------
// Stage 1: trace. Writes rs_out_a (vis, blocker_dist_m, far vote or 0, foliage) and rs_out_b
// (geometric normal, view depth; RS_NONE where skipped).
// ---------------------------------------------------------------------------

// sf:RT_MAP_HOLD+
// Measure only committed opaque sun hits. Misses have distance reach,
// and later stages assign a neighboring distance even to sunlit samples.
fn rs_far_vote(vis: f32, blocker_m: f32) -> f32 {
    if (!lk_regional_view() && vis == 0.0 && blocker_m < rs.fwd.w) {
        return smoothstep(85.0, 130.0, blocker_m);
    }
    return 0.0;
}
// sf:end
@compute @workgroup_size(8, 8)
fn rs_trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rs.size.x || gid.y >= rs.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let px = min(hp * 2, vec2<i32>(rs.size.zw) - 1);
    let gn = textureLoad(rs_gb_n, px, 0);
    let l_len2 = dot(look.key_dir.xyz, look.key_dir.xyz);
    if (gn.a < 0.25 || look.key_dir.w <= 0.0 || look.sun.y <= -0.02 || l_len2 < 1e-6) {
        textureStore(rs_out_a, hp, vec4<f32>(1.0, rs.fwd.w, 0.0, 0.0));
        textureStore(rs_out_b, hp, vec4<f32>(0.0, 1.0, 0.0, RS_NONE));
        return;
    }
    let c = rs_pos(px);
    let vd = dot(c.xyz, rs.fwd.xyz);
    if (c.w <= 0.0 || vd <= 0.0 || vd >= rs.limits.y) {
        textureStore(rs_out_a, hp, vec4<f32>(1.0, rs.fwd.w, 0.0, 0.0));
        textureStore(rs_out_b, hp, vec4<f32>(0.0, 1.0, 0.0, RS_NONE));
        return;
    }
    let v = normalize(-c.xyz);
    var n = normalize(gn.xyz * 2.0 - 1.0);
    if (dot(n, v) < 0.0) {
        n = -n; // two-sided geometry viewed from behind
    }
    let l_sun = look.key_dir.xyz * inverseSqrt(l_len2);
    let nl = dot(n, l_sun);
    // Early-out backfacing surfaces (tiny margin for slightly bowed glass normals).
    let back_eps = select(0.0, -0.03, gn.a >= 0.85);
    if (nl <= back_eps) {
        textureStore(rs_out_a, hp, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        textureStore(rs_out_b, hp, vec4<f32>(0.0, 1.0, 0.0, RS_NONE));
        return;
    }
    // Spatially blue-noise-like Interleaved Gradient Noise + R2 temporal shift
    // over the physical 0.5334 deg solar disc (`rs.params.z = tan(0.5334 deg / 2)`).
    let frame_u = u32(rs.cam.w);
    let p_f = vec2<f32>(gid.xy);
    let ign0 = fract(52.9829189 * fract(dot(p_f, vec2<f32>(0.06711056, 0.00583715))));
    let ign1 = fract(52.9829189 * fract(dot(p_f + vec2<f32>(17.0, 31.0), vec2<f32>(0.06711056, 0.00583715))));
    let r2 = f32(frame_u % 4096u) * vec2<f32>(0.7548776662, 0.5698402910);
    let u = fract(vec2<f32>(ign0, ign1) + select(r2, vec2<f32>(0.0), rs_fixed()));
    let jitter_w = smoothstep(0.005, 0.04, nl);
    let r_disc = sqrt(u.x) * rs.params.z * jitter_w;
    let phi = 6.2831853 * u.y;
    let tb = rt_basis(l_sun);
    var l_ray = normalize(l_sun + (tb[0] * cos(phi) + tb[1] * sin(phi)) * r_disc);
    if (dot(l_ray, n) < 0.002) {
        l_ray = l_sun;
    }
    let world = c.xyz + rs.cam.xyz;
    let graz = 1.0 - smoothstep(0.05, 0.45, max(nl, 0.0));
    let o = world + n * rs_lift(vd, graz);
    let tmin = clamp(vd * 0.0008, 0.004, 0.035);
    let res = rt_sun_visibility_primary(o, l_ray, tmin, rs.fwd.w);
    let vis = clamp(res.x, 0.0, 1.0);
    let blocker_d = clamp(res.y, 0.0, rs.fwd.w);
    let fol = clamp(res.z, 0.0, 1.0);
// sf:RT_MAP_HOLD+
    textureStore(rs_out_a, hp, vec4<f32>(vis, blocker_d, rs_far_vote(vis, blocker_d), fol));
// sf:RT_MAP_HOLD-
    textureStore(rs_out_a, hp, vec4<f32>(vis, blocker_d, 0.0, fol));
// sf:end
    textureStore(rs_out_b, hp, vec4<f32>(n, vd));
}

// sf:RT_CONTACT+
// ---------------------------------------------------------------------------
// (`--rt-contact`) Stage 1b: contact refinement. A half-resolution texel holds the sample of
// one pixel of its 2 x 2 quad; where the sun's visibility changes round it (a 3 x 3 of
// samples that disagree) near its blocker, or where it sits in a close blocker's shade (a
// tyre's, a shoe's, a pole's foot), the quad's other three pixels are traced too (each its
// own position, normal and point on the solar disc) and the texel keeps their mean: the
// shadow's edge as the full-resolution pixels see it (a thin pole's line is not missed, and
// the composite's bilinear upsample reads a coverage, not a 2-pixel stair step).
// Writes the same channels as the trace for the temporal stage.
// ---------------------------------------------------------------------------

// The trace's sample at full-resolution pixel `px` on the texel's plane (`n0`, camera-relative
// `c0`), or vis < 0 when the pixel is another surface (or sky).
fn rs_contact_sample(px: vec2<i32>, c0: vec3<f32>, n0: vec3<f32>, vd0: f32, salt: vec2<f32>) -> vec3<f32> {
    let gn = textureLoad(rs_gb_n, px, 0);
    if (gn.a < 0.25) {
        return vec3<f32>(-1.0, 0.0, 0.0);
    }
    let c = rs_pos(px);
    let vd = dot(c.xyz, rs.fwd.xyz);
    if (c.w <= 0.0 || (lk_regional_view() && (vd <= 0.0 || vd >= rs.limits.y))) {
        return vec3<f32>(-1.0, 0.0, 0.0);
    }
    // the texel's own surface only (the composite tests the texel's depth against the pixel's)
    if (abs(dot(c.xyz - c0, n0)) > 0.02 + 0.004 * vd0) {
        return vec3<f32>(-1.0, 0.0, 0.0);
    }
    let v = normalize(-c.xyz);
    var n = normalize(gn.xyz * 2.0 - 1.0);
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    if (dot(n, n0) < 0.7) {
        return vec3<f32>(-1.0, 0.0, 0.0);
    }
    let l_sun = normalize(look.key_dir.xyz);
    let nl = dot(n, l_sun);
    let back_eps = select(0.0, -0.03, gn.a >= 0.85);
    if (nl <= back_eps) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let p_f = vec2<f32>(px) + salt;
    let ign0 = fract(52.9829189 * fract(dot(p_f, vec2<f32>(0.06711056, 0.00583715))));
    let ign1 = fract(52.9829189 * fract(dot(p_f + vec2<f32>(17.0, 31.0), vec2<f32>(0.06711056, 0.00583715))));
    let frame_u = u32(rs.cam.w);
    let r2 = f32(frame_u % 4096u) * vec2<f32>(0.7548776662, 0.5698402910);
    let u = fract(vec2<f32>(ign0, ign1) + select(r2, vec2<f32>(0.0), rs_fixed()));
    let jitter_w = smoothstep(0.005, 0.04, nl);
    let r_disc = sqrt(u.x) * rs.params.z * jitter_w;
    let phi = 6.2831853 * u.y;
    let tb = rt_basis(l_sun);
    var l_ray = normalize(l_sun + (tb[0] * cos(phi) + tb[1] * sin(phi)) * r_disc);
    if (dot(l_ray, n) < 0.002) {
        l_ray = l_sun;
    }
    let world = c.xyz + rs.cam.xyz;
    let graz = 1.0 - smoothstep(0.05, 0.45, max(nl, 0.0));
    let tmin = clamp(vd * 0.0008, 0.004, 0.035);
    let res = rt_sun_visibility_primary(world + n * rs_lift(vd, graz), l_ray, tmin, rs.fwd.w);
    return vec3<f32>(clamp(res.x, 0.0, 1.0), clamp(res.y, 0.0, rs.fwd.w), clamp(res.z, 0.0, 1.0));
}

@compute @workgroup_size(8, 8)
fn rs_refine(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rs.size.x || gid.y >= rs.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let cur = textureLoad(rs_in_a, hp, 0);
    let dims = vec2<i32>(rs.size.xy);
    let full = vec2<i32>(rs.size.zw);
    let px = min(hp * 2, full - 1);
    let gn = textureLoad(rs_gb_n, px, 0);
    let c = rs_pos(px);
    let vd = dot(c.xyz, rs.fwd.xyz);
    let l_len2 = dot(look.key_dir.xyz, look.key_dir.xyz);
    if (gn.a < 0.25 || c.w <= 0.0 || vd <= 0.0 || vd >= rs.limits.y || look.key_dir.w <= 0.0 || look.sun.y <= -0.02 || l_len2 < 1e-6) {
        textureStore(rs_out_a, hp, cur);
        return;
    }
    var n0 = normalize(gn.xyz * 2.0 - 1.0);
    if (dot(n0, -c.xyz) < 0.0) {
        n0 = -n0;
    }
    // a face turned from the sun is shade already (the trace marks it vis 0 at distance 0)
    if (dot(n0, look.key_dir.xyz * inverseSqrt(l_len2)) <= select(0.0, -0.03, gn.a >= 0.85) || (cur.x < 0.01 && cur.y <= 0.0)) {
        textureStore(rs_out_a, hp, cur);
        return;
    }
    // Disagreement round the texel, and the nearest blocker that shades any of it.
    var vmin = cur.x;
    var vmax = cur.x;
    var bd = select(rs.fwd.w, cur.y, cur.x < 0.99);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let q = clamp(hp + vec2<i32>(dx, dy), vec2<i32>(0), dims - 1);
            let s = textureLoad(rs_in_a, q, 0);
            if (s.x < 0.01 && s.y <= 0.0) {
                continue;
            }
            vmin = min(vmin, s.x);
            vmax = max(vmax, s.x);
            if (s.x < 0.99) {
                bd = min(bd, s.y);
            }
        }
    }
    // An edge near its blocker (farther off the penumbra is wider than the quad and the a-trous
    // filter's reach takes it: 6 m is a 5.6 cm penumbra, under a pole's width), or a close
    // blocker's own shade (contact: 1.5 m).
    let edge = vmax - vmin > 0.35 && bd < 6.0;
    let contact = cur.x < 0.99 && cur.y < 1.5;
    if (!(edge || contact)) {
        textureStore(rs_out_a, hp, cur);
        return;
    }
    var vis_sum = cur.x;
    var vis_lo = cur.x;
    var bd_min = select(rs.fwd.w, cur.y, cur.x < 0.99);
    var fol = cur.a;
// sf:RT_CONTACT&RT_MAP_HOLD+
    var far_vote = cur.b;
// sf:RT_CONTACT+
    var cnt = 1.0;
    let offs = array<vec2<i32>, 3>(vec2<i32>(1, 0), vec2<i32>(0, 1), vec2<i32>(1, 1));
    for (var k = 0; k < 3; k++) {
        let sp = min(px + offs[k], full - 1);
        let s = rs_contact_sample(sp, c.xyz, n0, vd, vec2<f32>(f32(k) * 7.0 + 3.0, f32(k) * 13.0 + 5.0));
        if (s.x < 0.0) {
            continue;
        }
        vis_sum = vis_sum + s.x;
        vis_lo = min(vis_lo, s.x);
        if (s.x < 0.99) {
            bd_min = min(bd_min, s.y);
        }
        fol = max(fol, s.z);
// sf:RT_CONTACT&RT_MAP_HOLD+
        // One vote per half texel even when several subrays hit.
        far_vote = max(far_vote, rs_far_vote(s.x, s.y));
// sf:RT_CONTACT+
        cnt = cnt + 1.0;
    }
    var vis = vis_sum / cnt;
    // A thin line (sunlit within two texels on both sides along a row, a column or a diagonal:
    // a pole's, a sign post's, a wire's, a railing bar's shadow, under 4 full-resolution pixels
    // across) is narrower than the composite's bilinear upsample carries: at the quad's mean it
    // comes out a faint grey and the sign's plate reads detached from its post. Its texels keep
    // their darkest sample, so the line keeps its darkness (it widens by under a pixel).
    if (vis < 0.9 && vis_lo < 0.5) {
        let dirs = array<vec2<i32>, 4>(vec2<i32>(1, 0), vec2<i32>(0, 1), vec2<i32>(1, 1), vec2<i32>(1, -1));
        var thin = false;
        for (var k = 0; k < 4; k++) {
            let d = dirs[k];
            let a = max(rs_refine_lit(hp + d, dims), rs_refine_lit(hp + 2 * d, dims));
            let b = max(rs_refine_lit(hp - d, dims), rs_refine_lit(hp - 2 * d, dims));
            thin = thin || (a > 0.5 && b > 0.5);
        }
        if (thin) {
            vis = mix(vis, vis_lo, 0.85);
        }
    }
    let out_bd = select(cur.y, bd_min, vis < 0.99);
// sf:RT_CONTACT&RT_MAP_HOLD+
    textureStore(rs_out_a, hp, vec4<f32>(vis, out_bd, far_vote, fol));
// sf:RT_CONTACT&!RT_MAP_HOLD+
    textureStore(rs_out_a, hp, vec4<f32>(vis, out_bd, 0.0, fol));
// sf:RT_CONTACT+
}

// 1 where the trace's sample at half-resolution texel `q` is sunlit (0.92 and over), else 0.
fn rs_refine_lit(q: vec2<i32>, dims: vec2<i32>) -> f32 {
    if (any(q < vec2<i32>(0)) || any(q >= dims)) {
        return 0.0;
    }
    return select(0.0, 1.0, textureLoad(rs_in_a, q, 0).x >= 0.92);
}

// sf:end
// ---------------------------------------------------------------------------
// Stage 2: temporal. Reprojects history with depth/normal rejection, clamps
// tightly to this frame's 3x3 neighborhood (1.5 sigma intersected with [min, max])
// and caps history on close blockers & camera velocity for zero ghost trails.
// Channel .a carries raster hold for lacy crown shadows and, optionally,
// mixed near and distant occluders. Only positive sun lifts are affected.
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn rs_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rs.size.x || gid.y >= rs.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let cur = textureLoad(rs_in_a, hp, 0);
    let g = textureLoad(rs_in_b, hp, 0);
    if (g.w < 0.0) {
        textureStore(rs_out_a, hp, vec4<f32>(1.0, rs.fwd.w, 0.0, 0.0));
        textureStore(rs_out_m, hp, vec4<f32>(0.0));
        return;
    }
    let dims = vec2<i32>(rs.size.xy);
    let z_tol_n = 0.05 * g.w + min(0.20, 0.03 * g.w + 0.015);
    var m1 = 0.0;
    var m2 = 0.0;
    var vmin = 1.0;
    var vmax = 0.0;
    var min_bd = rs.fwd.w;
    var fol_max = cur.a;
// sf:RT_MAP_HOLD+
    var strongest_far = 0.0;
    var second_far = 0.0;
    var largest_bd = 0.0;
// sf:end
    var cnt = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let nq = clamp(hp + vec2<i32>(dx, dy), vec2<i32>(0), dims - 1);
            let ng = textureLoad(rs_in_b, nq, 0);
            if (ng.w >= 0.0 && abs(ng.w - g.w) < z_tol_n && dot(ng.xyz, g.xyz) > 0.85) {
                let s = textureLoad(rs_in_a, nq, 0);
                m1 = m1 + s.x;
                m2 = m2 + s.x * s.x;
                vmin = min(vmin, s.x);
                vmax = max(vmax, s.x);
                if (s.x < 0.99) {
                    min_bd = min(min_bd, s.y);
                }
                fol_max = max(fol_max, s.a);
// sf:RT_MAP_HOLD+
                largest_bd = max(largest_bd, s.y);
                // Require two distinct supported texels. Clamped border
                // duplicates and the wider crown dilation below do not vote.
                if (all(nq == hp + vec2<i32>(dx, dy))) {
                    second_far = max(second_far, min(strongest_far, s.b));
                    strongest_far = max(strongest_far, s.b);
                }
// sf:end
                cnt = cnt + 1.0;
            }
        }
    }
    // 2-half-res-pixel cross dilation so real alpha-tested leaf tips extending slightly
    // past the icosphere proxy still preserve crisp CSM leaf shadows (no-op where CSM is sunlit).
    if (fol_max < 0.5) {
        let offs = array<vec2<i32>, 4>(vec2<i32>(-2, 0), vec2<i32>(2, 0), vec2<i32>(0, -2), vec2<i32>(0, 2));
        for (var k = 0; k < 4; k++) {
            let nq = clamp(hp + offs[k], vec2<i32>(0), dims - 1);
            let ng = textureLoad(rs_in_b, nq, 0);
            if (ng.w >= 0.0 && abs(ng.w - g.w) < z_tol_n * 1.5 && dot(ng.xyz, g.xyz) > 0.85) {
                fol_max = max(fol_max, textureLoad(rs_in_a, nq, 0).a);
            }
        }
    }
    let inv_cnt = 1.0 / max(cnt, 1.0);
    let n_mean = m1 * inv_cnt;
    let n_var = max(m2 * inv_cnt - n_mean * n_mean, 0.0);
    let n_sigma = sqrt(n_var);
    // Propagate nearby blocker distance to sunlit penumbra pixels so a-trous
    // filters both sides of a shadow edge with the true physical penumbra width.
    let eff_bd = select(min(cur.y, min_bd), cur.y, cur.x < 0.99);
// sf:RT_MAP_HOLD+
    // Cross-fade out before the ordinary long-blocker handoff starts.
    // 0.35 is full positive-lift suppression in rc_upsample_shadow's consumer.
    let near_support = select(0.0, 1.0 - smoothstep(0.0, 85.0, min_bd), min_bd > 0.0);
    let map_hold = 0.35 * near_support * second_far;
// sf:end

    var hist = vec4<f32>(0.0);
    var mom = vec4<f32>(0.0);
    var vel_px = 0.0;
    var has_hist = false;
    if (rs.prev_cam.w > 0.5) {
        let px = min(hp * 2, vec2<i32>(rs.size.zw) - 1);
        let c = rs_pos(px);
        let world = c.xyz + rs.cam.xyz;
        let clip = rs.prev_vp * vec4<f32>(world, 1.0);
        if (clip.w > 1e-4) {
            let uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
            let cur_uv = (vec2<f32>(hp) + 0.5) / vec2<f32>(dims);
            vel_px = length((uv - cur_uv) * vec2<f32>(dims));
// sf:DRS-
            let f = uv * vec2<f32>(dims) - 0.5;
// sf:DRS+
            let packed_p = u32(max(rs.prev_fwd.w, 0.0) + 0.5);
            let pdims = select(dims, max(vec2<i32>(i32(packed_p & 4095u), i32(packed_p >> 12u)), vec2<i32>(1)), packed_p != 0u);
            let f = uv * vec2<f32>(pdims) - 0.5;
// sf:end
            let base = vec2<i32>(floor(f));
            let fr = f - floor(f);
            let expect = dot(world - rs.prev_cam.xyz, rs.prev_fwd.xyz);
            let z_tol = 0.025 * expect + min(0.08, 0.018 * expect + 0.008);
            var wsum = 0.0;
            for (var k = 0; k < 4; k++) {
                let o = vec2<i32>(k & 1, k >> 1);
                let q = base + o;
// sf:DRS-
                if (any(q < vec2<i32>(0)) || any(q >= dims)) {
// sf:DRS+
                if (any(q < vec2<i32>(0)) || any(q >= pdims)) {
// sf:end
                    continue;
                }
                let pg = textureLoad(rs_in_c, q, 0);
                if (pg.w < 0.0 || abs(pg.w - expect) > z_tol || dot(pg.xyz, g.xyz) < 0.90) {
                    continue;
                }
                let bw = select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1);
                hist = hist + textureLoad(rs_in_d, q, 0) * bw;
                mom = mom + textureLoad(rs_in_e, q, 0) * bw;
                wsum = wsum + bw;
            }
            if (wsum > 0.05) {
                hist = hist / wsum;
                mom = mom / wsum;
                has_hist = true;
            }
        }
    }

// sf:RT_MAP_HOLD+
    // A close caster can replace a distant wall over the same pavement.
    // The old range grants a visibility pad above 8 m and also widens the
    // spatial filter. Discard both only for nine fully blocked texels
    // within the short history cap. Keep partial coverage, proxy crowns
    // and regional lighting on the existing path.
    if (has_hist && hist.y > 8.0 && hist.y < rs.fwd.w * 0.95
        && all(hp > vec2i(0)) && all(hp + vec2i(1) < dims)
        && cnt == 9.0 && vmax == 0.0 && min_bd > 0.0 && largest_bd <= 3.0
        && strongest_far == 0.0 && fol_max == 0.0 && mom.w == 0.0
        && !lk_regional_view()) {
        has_hist = false;
    }
// sf:end
    if (!has_hist) {
// sf:RT_MAP_HOLD+
        textureStore(rs_out_a, hp, vec4<f32>(cur.x, eff_bd, n_var, max(fol_max, map_hold)));
        textureStore(rs_out_m, hp, vec4<f32>(1.0, cur.x, cur.x * cur.x, fol_max));
// sf:RT_MAP_HOLD-
        textureStore(rs_out_a, hp, vec4<f32>(cur.x, eff_bd, n_var, fol_max));
        textureStore(rs_out_m, hp, vec4<f32>(1.0, cur.x, cur.x * cur.x, eff_bd));
// sf:end
        return;
    }

    // Tight 1.5 sigma neighborhood variance clamp intersected with [vmin, vmax]
    // kills moving-car and walking-pedestrian shadow ghost trails immediately,
    // while giving distant static building penumbrae (> 8 m) a small anti-flicker pad.
    let pen_pad = 0.14 * smoothstep(8.0, 24.0, hist.y);
    let c_lo = clamp(max(vmin - pen_pad, n_mean - 1.5 * n_sigma - pen_pad), 0.0, 1.0);
    let c_hi = clamp(min(vmax + pen_pad, n_mean + 1.5 * n_sigma + pen_pad), 0.0, 1.0);
    let clamped_vis = clamp(hist.x, c_lo, c_hi);
    let clamp_delta = abs(hist.x - clamped_vis);
    let bd_delta = abs(hist.y - eff_bd) / max(min(hist.y, eff_bd) + 1.5, 1.5);
    var prev_n = mom.x;
    if (clamp_delta > 0.08 || (min_bd < 5.0 && bd_delta > 0.45)) {
        prev_n = min(prev_n, 1.0);
    }
    // Close blockers (wheels, shoes, hydrants, poles < 3 m) have negligible solar
    // penumbra noise and move dynamically -> short cap (3 frames); tall buildings
    // (> 12 m) get the full 8-frame cap for silky soft penumbrae.
    let close_max = mix(3.0, rs.params.w, smoothstep(2.0, 12.0, min_bd));
    let eff_max = max(1.0, mix(close_max, min(close_max, 3.0), smoothstep(1.0, 8.0, vel_px)));
    let n_frames = min(prev_n + 1.0, eff_max);
    let alpha = 1.0 / n_frames;
    let out_vis = clamp(mix(clamped_vis, cur.x, alpha), 0.0, 1.0);
    let prev_bd = select(hist.y, eff_bd, hist.y >= rs.fwd.w * 0.98 && eff_bd < rs.fwd.w * 0.98);
// sf:RT_MAP_HOLD+
    // The pavement can reproject perfectly after a walker has left its
    // shadow. Blending the old shoe distance with a distant building
    // then invents a street-scale blocker. Use this frame's distance
    // when two current hits support the city handoff and none is near.
    // Carry the handoff through spatial filtering without introducing
    // a persistent canopy vote.
    let blended_bd = mix(prev_bd, eff_bd, max(alpha, 0.35));
    let departed = min_bd >= 130.0 && min_bd < rs.fwd.w * 0.95
        && blended_bd < 130.0 && second_far > 0.0;
    // On the reverse transition the recorded far distance must not
    // displace an actual near hit. A propagated distance on a sunlit
    // miss, or a zero on a back face, does not establish a contact.
    let arrived = !lk_regional_view() && cur.x < 0.99 && cur.y > 0.0
        && cur.y < 85.0 && hist.y >= 130.0 && blended_bd >= 85.0;
    let out_bd = select(blended_bd, eff_bd, departed || arrived);
    let filter_hold = select(map_hold, max(map_hold, 0.35 * second_far), departed);
// sf:RT_MAP_HOLD-
    let out_bd = mix(prev_bd, eff_bd, max(alpha, 0.35));
// sf:end
    let m_vis = mix(mom.y, cur.x, alpha);
    let m_vis2 = mix(mom.z, cur.x * cur.x, alpha);
    let temp_var = max(m_vis2 - m_vis * m_vis, 0.0);
    let out_var = select(max(temp_var, n_var * 0.35), max(temp_var, n_var), n_frames < 4.0);
// sf:RT_MAP_HOLD+
    // Keep only the crown in the fourth moment lane (previously a
    // duplicate of hist.y). Never reproject last frame's mixed hold.
    let out_fol = clamp(max(fol_max, mix(mom.w, fol_max, max(alpha, 0.45))), 0.0, 1.0);
    textureStore(rs_out_a, hp, vec4<f32>(out_vis, out_bd, out_var, max(out_fol, filter_hold)));
    textureStore(rs_out_m, hp, vec4<f32>(n_frames, m_vis, m_vis2, out_fol));
// sf:RT_MAP_HOLD-
    let out_fol = clamp(max(fol_max, mix(hist.a, fol_max, max(alpha, 0.45))), 0.0, 1.0);
    textureStore(rs_out_a, hp, vec4<f32>(out_vis, out_bd, out_var, out_fol));
    textureStore(rs_out_m, hp, vec4<f32>(n_frames, m_vis, m_vis2, out_bd));
// sf:end
}

// ---------------------------------------------------------------------------
// Stage 3: 2x edge-aware a-trous spatial filter (3x3 Gaussian kernel at steps
// 1 and 2 -> hole-free 7x7 half-res / 14x14 full-res penumbra footprint).
// Penumbra reach scales with blocker distance so contact shadows stay sharp.
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn rs_atrous(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rs.size.x || gid.y >= rs.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let last = rs_step.y == 1u;
    let g0 = textureLoad(rs_in_b, hp, 0);
    let c0 = textureLoad(rs_in_a, hp, 0);
    if (last) {
        textureStore(rs_out_c, hp, vec4<f32>(g0.w));
    }
    if (g0.w < 0.0) {
        textureStore(rs_out_a, hp, vec4<f32>(1.0, rs.fwd.w, 0.0, 0.0));
        return;
    }
    let step = i32(rs_step.x);
    if (step == 0 || (c0.g >= rs.fwd.w * 0.98 && c0.b < 0.002)) {
        textureStore(rs_out_a, hp, c0);
        return;
    }
    // Physical penumbra width in half-res pixels at view depth g0.w.
    let pen_m = min(c0.g * rs.params.z, 1.25);
    let px_size_m = max(g0.w * look.ao_params.y * 2.0, 1e-4);
    let pen_px = clamp(pen_m / px_size_m, 0.0, 6.0);
    let pen_reach = smoothstep(0.18, 2.2, pen_px);
// sf:RT_CONTACT-
    let var_boost = smoothstep(0.015, 0.12, c0.b) * select(0.45, 0.85, step == 1);
// sf:RT_CONTACT+
    // (`--rt-contact`) Under about a texel of physical penumbra the variance is the edge's own
    // (rs_refine's quad coverage of a pole's, a shoe's, a kerb's line), not penumbra noise: it
    // does not widen the filter there, so a thin contact shadow keeps its darkness and its edge.
    let var_boost = smoothstep(0.015, 0.12, c0.b) * select(0.45, 0.85, step == 1) * smoothstep(0.6, 2.0, pen_px);
// sf:end
    var reach = clamp(max(pen_reach, var_boost), 0.0, 1.0);
    if (step > 1) {
        // Keep tight contact shadows (< 0.5 half-res px penumbra) out of wide step-2 taps.
        reach = reach * smoothstep(0.35, 1.6, pen_px);
    }
    if (reach <= 0.001) {
        textureStore(rs_out_a, hp, c0);
        return;
    }
    let dims = vec2<i32>(rs.size.xy);
    let p0 = rs_ray_rel(hp, g0.w);
    let kern = array<f32, 3>(0.25, 0.5, 0.25);
    let tol = min(0.20, max(0.008, g0.w * 0.025)) * (1.0 + 0.015 * g0.w) * f32(step);
    let sd = sqrt(max(c0.b, 0.0)) / (1.0 + f32(rs_step.z));
    let vstop = 2.5 * sd + 0.06;
    var vis_sum = 0.0;
    var bd_sum = 0.0;
    var var_w2 = 0.0;
    var fol_max = c0.a;
    var wsum = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let q = hp + vec2<i32>(dx, dy) * step;
            if (any(q < vec2<i32>(0)) || any(q >= dims)) {
                continue;
            }
            let gq = textureLoad(rs_in_b, q, 0);
            if (gq.w < 0.0) {
                continue;
            }
            let wn = pow(max(dot(g0.xyz, gq.xyz), 0.0), 64.0);
            let pq = rs_ray_rel(q, gq.w);
            let wp = exp(-abs(dot(pq - p0, g0.xyz)) / tol);
            let cq = textureLoad(rs_in_a, q, 0);
            if (wn * wp > 0.25) {
                fol_max = max(fol_max, cq.a);
            }
            let wv = exp(-abs(cq.x - c0.x) / vstop);
            let centre = dx == 0 && dy == 0;
            let k = select(kern[dx + 1] * kern[dy + 1] * reach, kern[1] * kern[1], centre);
            let w = k * wn * wp * wv;
            vis_sum = vis_sum + cq.x * w;
            bd_sum = bd_sum + cq.y * w;
            var_w2 = var_w2 + w * w * cq.z;
            wsum = wsum + w;
        }
    }
    if (wsum <= 1e-6) {
        textureStore(rs_out_a, hp, c0);
        return;
    }
    let out_vis = clamp(vis_sum / wsum, 0.0, 1.0);
    let out_bd = bd_sum / wsum;
    let out_var = var_w2 / max(wsum * wsum, 1e-8);
    textureStore(rs_out_a, hp, vec4<f32>(out_vis, out_bd, out_var, fol_max));
}

// ---------------------------------------------------------------------------
// Stage 4 (`--sun-footprint`): the full-resolution answer. A pixel whose half-resolution
// neighbours agree takes their blend, as the composite would. Where they differ and the
// sun's disc blurs the edge under rs.rule.y pixels, or no neighbour lies on the pixel's
// surface, the pixel traces its own rays: fixed points of the disc, no history.
// ---------------------------------------------------------------------------

const RS_EDGE_RAYS: u32 = 4u;

// sf:INTERIOR_DAYLIGHT+
// A 4 x 4 neighbourhood samples 32 strata of the eye-to-surface segment.
// In air a sun ray starts at the sample itself, with no surface-normal bias.
// Use the surface pass's casters, including the folds of backlit cloth.
fn rs_air(c: vec3f, n: vec3f, pixel: vec2u, sun: vec3f) -> f32 {
    if (rs.rule.z <= 0. || look.sun.y <= 0.) { return 0.; }
    let eye = rs.cam.xyz;
    if (rt_iv_eval(eye).seal_sky <= .5 || rt_iv_eval(eye + c + .01 * n).seal_sky <= .5) { return 0.; }
    let lane = (pixel.x * 5u + pixel.y * 4u) & 15u;
    let offset = (f32(lane) + .5) / 32.;
    var light = 0.;
    for (var i = 0; i < 2; i++) {
        let t = offset + .5 * f32(i);
        let p = eye + t * c;
        let room = rt_iv_eval(p);
        if (room.seal_sky > .5 && room.seal_sun < 1.) {
            let v = rt_sun_visibility_primary(p, sun, .001, rs.fwd.w);
            light += clamp(v.x, 0., 1.) * (1. - room.seal_sun);
        }
    }
    // Store the illuminated optical depth in thousandths, well within
    // half precision even for a one metre path through clear air.
    return 500. * length(c) * rs.rule.z * light * rt_solar_transmission();
}
// sf:end

// The penumbra's width in pixels (sun_rule.rs `penumbra_px`).
fn rs_penumbra_px(blocker_m: f32, vd: f32) -> f32 {
    return blocker_m * rs.params.z * 2.0 / max(vd * look.ao_params.y, 1e-6);
}

@compute @workgroup_size(8, 8)
fn rs_edge(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rs.size.z || gid.y >= rs.size.w) {
        return;
    }
    let p = vec2<i32>(gid.xy);
    let gn = textureLoad(rs_gb_n, p, 0);
    let l_len2 = dot(look.key_dir.xyz, look.key_dir.xyz);
    var c = vec4<f32>(0.0);
    var vd = 0.0;
    if (gn.a >= 0.25 && look.key_dir.w > 0.0 && look.sun.y > -0.02 && l_len2 >= 1e-6) {
        c = rs_pos(p);
        vd = dot(c.xyz, rs.fwd.xyz);
    }
    if (c.w <= 0.0 || vd <= 0.0 || vd >= rs.limits.y) {
        textureStore(rs_out_a, p, vec4<f32>(1.0, rs.fwd.w, 0.0, 0.0));
        textureStore(rs_out_c, p, vec4<f32>(-1.0));
        return;
    }
    var n = normalize(gn.xyz * 2.0 - 1.0);
    if (dot(n, -c.xyz) < 0.0) {
        n = -n;
    }
    let l_sun = look.key_dir.xyz * inverseSqrt(l_len2);
    let hd = vec2<i32>(rs.size.xy);
    let z_tol = 0.03 * vd + min(0.10, 0.02 * vd + 0.008);
    let f = (vec2<f32>(p) + 0.5) * 0.5 - 0.5;
    let base = vec2<i32>(floor(f));
    let fr = f - floor(f);
    var sum = vec4<f32>(0.0);
    var wsum = 0.0;
    var vmin = 1.0;
    var vmax = 0.0;
    var bd = rs.fwd.w;
    let near = min(p / 2, hd - 1);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let q = clamp(near + vec2<i32>(dx, dy), vec2<i32>(0), hd - 1);
            let g = textureLoad(rs_in_b, q, 0);
            if (g.w < 0.0 || abs(g.w - vd) > z_tol || dot(g.xyz, n) < 0.85) {
                continue;
            }
            let s = textureLoad(rs_in_a, q, 0);
            vmin = min(vmin, s.x);
            vmax = max(vmax, s.x);
            if (s.x < 0.99) {
                bd = min(bd, s.y);
            }
            let o = q - base;
            if (all(o >= vec2<i32>(0)) && all(o <= vec2<i32>(1))) {
                let bw = select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1) + 1e-4;
                sum = sum + s * bw;
                wsum = wsum + bw;
            }
        }
    }
    textureStore(rs_out_c, p, vec4<f32>(vd));
    let edge = vmax - vmin > 0.05 && rs_penumbra_px(bd, vd) < rs.rule.y;
// sf:INTERIOR_DAYLIGHT+
    // The solar disc projects to an ellipse on a tilted receiver. Its long
    // axis grows as 1 / cos(incidence) and foreshortens in the eye. Resolve
    // that footprint by sampling the actual disc, including on shallow walls
    // where the perpendicular estimate above would choose just four samples.
    let air = rs_air(c.xyz, n, gid.xy, l_sun);
    let incidence = max(dot(n, l_sun), 0.0);
    let view_cos = abs(dot(n, normalize(c.xyz)));
    let width = rs_penumbra_px(bd, vd) * max(1., view_cos / max(incidence, rs.params.z));
    let refine = (edge || (vmax - vmin > .05 && width < 2. * rs.rule.y)) &&
        rt_iv_eval(c.xyz + rs.cam.xyz + n * .01).seal_sky > .5;
    if (wsum > 0.0 && !edge && !refine) {
// sf:INTERIOR_DAYLIGHT-
    if (wsum > 0.0 && !edge) {
// sf:end
// sf:INTERIOR_DAYLIGHT+
        var resolved = sum / wsum;
        resolved.z = air;
        textureStore(rs_out_a, p, resolved);
// sf:INTERIOR_DAYLIGHT-
        textureStore(rs_out_a, p, sum / wsum);
// sf:end
        return;
    }
    let nl = dot(n, l_sun);
    if (nl <= select(0.0, -0.03, gn.a >= 0.85)) {
// sf:INTERIOR_DAYLIGHT+
        textureStore(rs_out_a, p, vec4f(0., 0., air, 0.));
// sf:INTERIOR_DAYLIGHT-
        textureStore(rs_out_a, p, vec4<f32>(0.0));
// sf:end
        return;
    }
    let graz = 1.0 - smoothstep(0.05, 0.45, max(nl, 0.0));
    let o = c.xyz + rs.cam.xyz + n * rs_lift(vd, graz);
    let tmin = clamp(vd * 0.0008, 0.004, 0.035);
    let tb = rt_basis(l_sun);
    let turn = fract(52.9829189 * fract(dot(vec2<f32>(p), vec2<f32>(0.06711056, 0.00583715))));
    var vis = 0.0;
    var hit = rs.fwd.w;
    var fol = 0.0;
// sf:INTERIOR_DAYLIGHT+
    // Opposite pairs cancel the centroid error. A common rotation avoids
    // projecting the per-pixel noise pattern onto a stationary edge.
    let count = select(RS_EDGE_RAYS, 32u, refine);
// sf:INTERIOR_DAYLIGHT-
    let count = RS_EDGE_RAYS;
    let air = 0.;
// sf:end
    for (var k = 0u; k < count; k++) {
// sf:INTERIOR_DAYLIGHT+
        let stratum = select(f32(k) + .5, f32(k & ~1u) + 1., refine);
        let angle = select(turn + f32(k) * .618034, f32(k >> 1u) * .618034 + .5 * f32(k & 1u), refine);
// sf:INTERIOR_DAYLIGHT-
        let stratum = f32(k) + .5;
        let angle = turn + f32(k) * .618034;
// sf:end
        let r = sqrt(stratum / f32(count)) * rs.params.z * smoothstep(0.005, 0.04, nl);
        let phi = 6.2831853 * angle;
        var ray = normalize(l_sun + (tb[0] * cos(phi) + tb[1] * sin(phi)) * r);
        if (dot(ray, n) < 0.002) {
            ray = l_sun;
        }
        let res = rt_sun_visibility_primary(o, ray, tmin, rs.fwd.w);
        vis = vis + clamp(res.x, 0.0, 1.0);
        if (res.x < 0.99) {
            hit = min(hit, res.y);
        }
        fol = max(fol, clamp(res.z, 0.0, 1.0));
    }
    textureStore(rs_out_a, p, vec4<f32>(vis / f32(count), hit, air, fol));
}
