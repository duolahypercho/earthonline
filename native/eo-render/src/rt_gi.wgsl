// Ray-traced one-bounce diffuse light (`--rt-gi`, rt_gi.rs): three compute
// stages at half the output's resolution on the city's opaque depth and its
// G-buffer (written by the city pass, `fs_rtg` in rt_gi_use.wgsl), then the
// deferred composite (rt_gi_composite.wgsl) in the same frame. rt_scene.rs
// `module_source` prepends the ray-query extension, the look's common code,
// the street constants and the traced scene (rt_scene.wgsl, group 0).
//
//  * `rt_trace`: the surface point from the depth and its normal from the
//    G-buffer (the vertex normal the city shaded with), one cosine-distributed
//    ray into the traced scene. A ray that leaves it takes the rig's sky in
//    its direction (the hemisphere light's radiance); a ray that hits takes
//    the hit's Lambert light (rt_scene.wgsl `rt_hit_light`, the rig's sky at
//    the hit x RT_HIT_SKY). Writes the irradiance without the rig's ambient
//    and environment terms (rgb) and whether the ray left the scene (a: the
//    environment's visible share, the composite scales the environment term by
//    it), and the point's normal and view depth.
//  * `rt_temporal`: the previous frame's history at the point, reprojected
//    with the previous camera and refused where its depth or normal is another
//    surface's, blended with this frame's sample over up to RT_MAX_FRAMES
//    frames (a running mean). It also keeps the running moments of a guide
//    value (`rt_guide`: the irradiance the sample stands for, the
//    environment's share at the painted-facade class) for the filter's
//    luminance stop.
//  * `rt_atrous`: an edge-aware a-trous filter (5 x 5 B3 spline at a step of
//    1, 2, 4 texels), its weights stopped by the point's plane and normal and
//    by the guide value against the history's standard deviation (a
//    variance-guided stop: coplanar ground in and out of a deck's shade stays
//    apart); the last pass writes the result and its view depth for the
//    composite.

struct RtTrace {
    // xyz the eye, w the frame index (exact in a float to 2^24)
    cam: vec4<f32>,
    // xyz forward, w ray reach (m)
    fwd: vec4<f32>,
    // the current frame's camera (world -> clip), for screen-space ray marching
    cur_vp: mat4x4<f32>,
    // the previous frame's camera (world -> clip), its eye (w 1: a history is
    // usable) and its forward
    prev_vp: mat4x4<f32>,
    prev_cam: vec4<f32>,
    prev_fwd: vec4<f32>,
    // x origin offset (m), y origin offset per metre of view depth, z the sky's
    // share at a hit, w the most frames the history averages
    params: vec4<f32>,
    // x the distance the result starts fading out at, y where it is gone, z the
    // filter's normal power, w its plane distance scale (m)
    fade: vec4<f32>,
    // half-resolution size (xy), full-resolution size (zw)
    size: vec4<u32>,
    // xy the frame's point in a direction's cell, z the probe rest's rule, w 1 while the points move
    jitter: vec4<f32>,
};


// The frame's inputs (group 1): the trace uniform, the city's opaque depth,
// the G-buffer's normal (rgb n x 0.5 + 0.5, a 1 where the city shaded a texel).
@group(1) @binding(0) var<uniform> rt: RtTrace;
@group(1) @binding(1) var rt_depth: texture_depth_2d;
@group(1) @binding(2) var rt_gb_n: texture_2d<f32>;
// st:SCREEN_TRACE+
@group(1) @binding(4) var rt_prev_hdr: texture_2d<f32>;
// st:end

// The stage's own targets (group 2; rt_gi.rs makes one layout a stage with
// only the bindings its entry point reads): trace 4 5; temporal 0 1 2 3 8, 4 5;
// a-trous 0 1 2, 4 6 7. Temporal writes the per-frame sky term at 11,
// and the filter reads it at 12 in every pass.
@group(2) @binding(0) var rt_in_a: texture_2d<f32>;
@group(2) @binding(1) var rt_in_b: texture_2d<f32>;
@group(2) @binding(2) var rt_in_c: texture_2d<f32>;
@group(2) @binding(3) var rt_in_d: texture_2d<f32>;
@group(2) @binding(4) var rt_out_a: texture_storage_2d<rgba16float, write>;
@group(2) @binding(5) var rt_out_b: texture_storage_2d<rgba32float, write>;
@group(2) @binding(11) var rt_out_sky: texture_storage_2d<r32float, write>;
@group(2) @binding(12) var rt_in_sky: texture_2d<f32>;
// sf:SURFACE_LIGHTING-
@group(2) @binding(6) var rt_out_c: texture_storage_2d<r32float, write>;
// sf:SURFACE_LIGHTING+
@group(2) @binding(6) var rt_out_c: texture_storage_2d<rg32float, write>;
@group(2) @binding(9) var rt_direction: texture_2d<f32>;
@group(2) @binding(10) var rt_previous_direction: texture_2d<f32>;

@group(1) @binding(3) var rt_gb_finish: texture_2d<f32>;

// Integrate the unresolved lobe with the existing cosine rays. The
// material's directional albedo is already applied in the composite.
// Fade to the hemisphere at grazing views where cosine sampling is noisy.
fn rt_broad_weight(n: vec3f, v: vec3f, d: vec3f, perceptual: f32) -> f32 {
    let nv = clamp(dot(n, v), 0., 1.);
    let nl = max(0., dot(n, d));
    let nh2 = (nv + nl) * (nv + nl) / max(1e-5, 2. + 2. * dot(v, d));
    let rough = clamp(perceptual, 0.50, 1.);
    let a2 = rough * rough * rough * rough;
    let den = 1. + (a2 - 1.) * min(nh2, 1.);
    let smith = nl * sqrt(a2 + (1. - a2) * nv * nv)
              + nv * sqrt(a2 + (1. - a2) * nl * nl);
    let albedo = lk_rough_albedo(nv, rough).x;
    let weight = a2 / max(1e-5, 2. * den * den * smith * albedo);
    return mix(1., weight, smoothstep(0.42, 0.84, nv));
}

fn rt_direction_ratio(pair: vec2f) -> f32 {
    return select(1., pair.x / max(1e-6, pair.y), pair.y > 1e-6);
}
// sf:end
@group(2) @binding(7) var<uniform> rt_step: vec4<u32>;
@group(2) @binding(8) var rt_in_e: texture_2d<f32>;

// a ray in a texel of sky or past the fade: none.
const RT_NONE: f32 = -1.0;
// the filter's guide stop: standard deviations of the history, and a floor (a
// share of the centre's value) so a converged texel still averages its peers.
const RT_LUMA_SIGMA: f32 = 4.0;
const RT_LUMA_FLOOR: f32 = 0.1;

// The surface point from an already-loaded depth sample, camera-relative.
fn rt_pos_from_depth(p: vec2<i32>, d: f32) -> vec3<f32> {
    let dims = vec2<f32>(rt.size.zw);
    let uv = (vec2<f32>(p) + 0.5) / dims;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let w = look.inv_view_proj * ndc;
    return w.xyz / w.w;
}

// The surface point from the depth (surfaces_ao.wgsl `ao_pos`), camera-relative.
fn rt_pos(px: vec2<i32>) -> vec4<f32> {
    let dims = vec2<i32>(rt.size.zw);
    let p = clamp(px, vec2<i32>(0), dims - 1);
    let d = textureLoad(rt_depth, p, 0);
    return lk_rt_receiver(rt_pos_from_depth(p, d), d, rt.fade.y);
}

// st:SCREEN_TRACE+
// Lumen-style Screen-Trace-First: fast 8-step jittered screen-space ray march
// (0.15 m to 4.5 m) against the current depth buffer, sampling previous-frame
// lit HDR radiance on a thickness-validated hit so hardware BVH traversal can
// be skipped for nearby bounce (walls, foliage, cars, pedestrians, emissives).
// Returns vec4(radiance.rgb, 1.0) on a valid hit, or vec4(0.0) on miss/edge.
fn rt_screen_trace(o: vec3<f32>, d: vec3<f32>, jitter: f32) -> vec4<f32> {
    if (rt.prev_cam.w <= 0.5) {
        return vec4<f32>(0.0);
    }
    let hdr_dims = vec2<i32>(textureDimensions(rt_prev_hdr, 0));
    if (hdr_dims.x <= 1 || hdr_dims.y <= 1) {
        return vec4<f32>(0.0);
    }
    let depth_dims = vec2<i32>(rt.size.zw);
    let depth_dims_f = vec2<f32>(depth_dims);
    let hdr_dims_f = vec2<f32>(hdr_dims);
    const STEPS: i32 = 8;
    for (var i = 0; i < STEPS; i++) {
        let u0 = (f32(i) + jitter) / f32(STEPS);
        let t = mix(0.15, 4.5, u0 * u0);
        let p_w = o + d * t;
        let clip = rt.cur_vp * vec4<f32>(p_w, 1.0);
        if (clip.w <= 1e-4) {
            break;
        }
        let inv_w = 1.0 / clip.w;
        let uv = vec2<f32>(clip.x * inv_w * 0.5 + 0.5, 0.5 - clip.y * inv_w * 0.5);
        if (any(uv < vec2<f32>(0.01)) || any(uv > vec2<f32>(0.99))) {
            break;
        }
        let ray_ndc_z = clip.z * inv_w;
        let sp = clamp(vec2<i32>(uv * depth_dims_f), vec2<i32>(0), depth_dims - 1);
        let depth_z = textureLoad(rt_depth, sp, 0);
        if (depth_z <= 0.0) {
            continue;
        }
        // Reverse-Z: smaller NDC z is farther from the camera (behind the surface).
        if (ray_ndc_z < depth_z) {
            let surf_pos = rt_pos_from_depth(sp, depth_z);
            let ray_vd = dot(p_w - rt.cam.xyz, rt.fwd.xyz);
            let surf_vd = dot(surf_pos, rt.fwd.xyz);
            let dz = ray_vd - surf_vd;
            let thickness = clamp(0.18 + 0.012 * surf_vd, 0.18, 0.35);
            if (dz > 0.01 && dz < thickness) {
                let hit_w = surf_pos + rt.cam.xyz;
                let prev_clip = rt.prev_vp * vec4<f32>(hit_w, 1.0);
                if (prev_clip.w > 1e-4) {
                    let prev_inv_w = 1.0 / prev_clip.w;
                    let prev_uv = vec2<f32>(prev_clip.x * prev_inv_w * 0.5 + 0.5, 0.5 - prev_clip.y * prev_inv_w * 0.5);
                    let edge = min(min(prev_uv.x, 1.0 - prev_uv.x), min(prev_uv.y, 1.0 - prev_uv.y));
                    let border_ok = smoothstep(0.01, 0.06, edge);
                    if (border_ok > 0.25) {
                        let hp_prev = clamp(vec2<i32>(prev_uv * hdr_dims_f), vec2<i32>(0), hdr_dims - 1);
                        var rad = max(textureLoad(rt_prev_hdr, hp_prev, 0).rgb, vec3<f32>(0.0));
                        let rad_cap = 12.0 / max(look.key.w, 0.1);
                        let rad_lum = lk_luma(rad);
                        if (rad_lum > rad_cap) {
                            rad = rad * (rad_cap / max(rad_lum, 1e-5));
                        }
                        return vec4<f32>(rad, 1.0);
                    }
                }
                break;
            }
        }
    }
    return vec4<f32>(0.0);
}

// Importance-sampled hemisphere guidance: estimates the dominant bright incoming
// direction (using the nearest C0 DDGI probe when `RADIANCE_CACHE` is active,
// falling back to sky/key direction) and returns vec4(guide_dir, mix_alpha).
fn rt_guide_lobe(world: vec3<f32>, n: vec3<f32>) -> vec4<f32> {
// sf:RADIANCE_CACHE+
    let os = rc.origin_spacing[0];
    let c0_dims = rc.dims_pad[0].xyz;
    if (os.w > 0.0 && c0_dims.x >= 2u && c0_dims.y >= 2u && c0_dims.z >= 2u) {
        let gf = (world - os.xyz) / os.w;
        let max_c = vec3<f32>(c0_dims) - vec3<f32>(1.0);
        if (all(gf >= vec3<f32>(0.0)) && all(gf <= max_c)) {
            let gcell = vec3<i32>(round(gf)) + rc.scroll_offset[0].xyz;
            let tcoord = rc_toroidal_coord(gcell, c0_dims);
            let tb = rt_basis(n);
            let d0 = normalize(n + 0.65 * tb[0]);
            let d1 = normalize(n - 0.65 * tb[0]);
            let d2 = normalize(n + 0.65 * tb[1]);
            let d3 = normalize(n - 0.65 * tb[1]);
            let atlas = vec2<f32>(f32(RC_IRR_ATLAS_W), f32(RC_IRR_ATLAS_H));
            let s0 = textureSampleLevel(rc_irr_tex, rc_samp, rc_probe_atlas_uv(tcoord, c0_dims, d0, f32(RC_IRR_OCT), f32(RC_IRR_TILE), atlas), 0, 0.0);
            let s1 = textureSampleLevel(rc_irr_tex, rc_samp, rc_probe_atlas_uv(tcoord, c0_dims, d1, f32(RC_IRR_OCT), f32(RC_IRR_TILE), atlas), 0, 0.0);
            let s2 = textureSampleLevel(rc_irr_tex, rc_samp, rc_probe_atlas_uv(tcoord, c0_dims, d2, f32(RC_IRR_OCT), f32(RC_IRR_TILE), atlas), 0, 0.0);
            let s3 = textureSampleLevel(rc_irr_tex, rc_samp, rc_probe_atlas_uv(tcoord, c0_dims, d3, f32(RC_IRR_OCT), f32(RC_IRR_TILE), atlas), 0, 0.0);
            let l0 = lk_luma(max(s0.rgb, vec3<f32>(0.0))) * step(0.05, s0.a);
            let l1 = lk_luma(max(s1.rgb, vec3<f32>(0.0))) * step(0.05, s1.a);
            let l2 = lk_luma(max(s2.rgb, vec3<f32>(0.0))) * step(0.05, s2.a);
            let l3 = lk_luma(max(s3.rgb, vec3<f32>(0.0))) * step(0.05, s3.a);
            let l_sum = l0 + l1 + l2 + l3;
            let l_max = max(max(l0, l1), max(l2, l3));
            let l_min = min(min(l0, l1), min(l2, l3));
            let contrast = (l_max - l_min) / max(l_max + l_min, 1e-4);
            if (l_sum > 1e-4 && contrast > 0.15) {
                let gvec = d0 * l0 + d1 * l1 + d2 * l2 + d3 * l3;
                let glen = length(gvec);
                if (glen > 1e-4) {
                    return vec4<f32>(gvec / glen, clamp(contrast * 0.40, 0.0, 0.35));
                }
            }
        }
    }
// sf:end
    let sky_vec = look.key_dir.xyz * max(lk_luma(look.key.rgb), 0.05)
                + vec3<f32>(0.0, 1.0, 0.0) * max(lk_luma(look.hemi_sky.rgb), 0.15);
    let sky_len = length(sky_vec);
    if (sky_len > 1e-4) {
        let gd = sky_vec / sky_len;
        let ndg = dot(n, gd);
        if (ndg > 0.35) {
            return vec4<f32>(gd, 0.22 * smoothstep(0.35, 0.75, ndg));
        }
    }
    return vec4<f32>(n, 0.0);
}

// Energy-conserved 2-component MIS hemisphere sampler:
//   p_mix(d) = (1 - alpha) * (dot(n, d) / pi) + alpha * ((k + 1) / (2 * pi)) * max(dot(g, d), 0)^k
// Returns vec4(dir.xyz, inv_pdf_weight) where inv_pdf_weight = dot(n, d) / p_mix(d).
fn rt_sample_guided(n: vec3<f32>, g_alpha: vec4<f32>, u: vec2<f32>, u_sel: f32) -> vec4<f32> {
    const LOBE_K: f32 = 5.0;
    let g = g_alpha.xyz;
    let alpha = clamp(g_alpha.w, 0.0, 0.35);
    var d: vec3<f32>;
    if (alpha > 1e-4 && u_sel < alpha) {
        let cos_t = pow(max(1.0 - u.x, 1e-6), 1.0 / (LOBE_K + 1.0));
        let sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
        let phi = 6.2831853 * u.y;
        let gb = rt_basis(g);
        d = normalize(gb[0] * (sin_t * cos(phi)) + gb[1] * (sin_t * sin(phi)) + g * cos_t);
    } else {
        d = rt_cosine(n, u);
    }
    let nd = max(dot(n, d), 0.0);
    if (nd <= 1e-4) {
        return vec4<f32>(d, 0.0);
    }
    let p_cos = nd * (1.0 / LK_PI);
    let gd = max(dot(g, d), 0.0);
    let p_lobe = ((LOBE_K + 1.0) / (2.0 * LK_PI)) * pow(gd, LOBE_K);
    let p_mix = (1.0 - alpha) * p_cos + alpha * p_lobe;
    return vec4<f32>(d, nd / max(p_mix, 1e-6));
}
// st:end

// The irradiance and open share change with each pass. The normal and
// painted-facade sky term stay fixed for the entire frame.
fn rt_guide(v: vec4<f32>, sky_luma: f32) -> f32 {
    return lk_luma(v.rgb) + v.a * sky_luma;
}

// ---------------------------------------------------------------------------
// Stage 1: trace. Writes rt_out_a (irradiance without ambient and
// environment, the environment's open share) and rt_out_b (normal, view depth).
// ---------------------------------------------------------------------------

// sf:INTERIOR_PBR+
// (`--interior-pbr`) rt_scene.wgsl `rt_hit_light`: this pass is the diffuse light.
const RT_PASS_GI: bool = true;
// sf:end
// lp:entry
@compute @workgroup_size(8, 8)
fn rt_trace(@builtin(global_invocation_id) gid: vec3<u32>) {
// lp:prepare
    if (gid.x >= rt.size.x || gid.y >= rt.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
// lp:clear
// lp:filter textureStore(lp_support_out, hp, vec4f(0.));
    let px = min(hp * 2, vec2<i32>(rt.size.zw) - 1);
    let gn = textureLoad(rt_gb_n, px, 0);
    let c = rt_pos(px);
    let vd = dot(c.xyz, rt.fwd.xyz);
    if (gn.a < 0.25 || c.w <= 0.0 || vd >= rt.fade.y) {
        // sky, a surface the city did not shade (props, agents: drawn after), or past the fade.
        textureStore(rt_out_a, hp, vec4<f32>(0.0));
        textureStore(rt_out_b, hp, vec4<f32>(0.0, 1.0, 0.0, RT_NONE));
        return;
    }
// lp:origin
    let n = normalize(gn.xyz * 2.0 - 1.0);
// lp:receiver
    let world = c.xyz + rt.cam.xyz;
// sf:RT_REFINE-
    let o = world + n * (rt.params.x + rt.params.y * vd);
// sf:RT_REFINE+
    // (`--rt-refine`) up close the ray starts nearer the surface (a shelf, a sill, a kerb's lip)
    let o = world + n * (min(rt.params.x, max(0.004, vd * 0.005)) + rt.params.y * vd);
// sf:end
    var l = vec3<f32>(0.0);
    var open = 0.0;
// sf:LIGHT_FIELD+
    var lf_hit = false;
// sf:end
// lp:sample
// st:SCREEN_TRACE+
    let u_main = rt_rand2(gid.xy, u32(rt.cam.w), 0u);
    let u_aux = rt_rand2(gid.xy, u32(rt.cam.w), 1u);
    let g_alpha = rt_guide_lobe(world, n);
    let samp = rt_sample_guided(n, g_alpha, u_main, u_aux.y);
    let d = samp.xyz;
    let inv_pdf = samp.w;
    var need_hw = inv_pdf > 0.0;
    if (need_hw) {
        let st_hit = rt_screen_trace(o, d, u_aux.x);
        if (st_hit.a > 0.5) {
            l = st_hit.rgb;
            open = 0.0;
            need_hw = false;
// sf:LIGHT_FIELD+
            lf_hit = true;
// sf:end
        }
    }
// st:SCREEN_TRACE-
    let d = rt_cosine(n, rt_rand2(gid.xy, u32(rt.cam.w), 0u));
    let inv_pdf = LK_PI;
    let need_hw = true;
// st:end
// lp:radiance
    if (need_hw) {
        let h = rt_hit(o, d, 0.0, rt.fwd.w);
// lp:primary-hit
// lp:primary-route
// sf:LIGHT_FIELD-
        l = rt_hemi_radiance(d);
// sf:LIGHT_FIELD+
        lf_hit = h.hit;
        // (`--light-field`) a ray that leaves the scene takes the sky's radiance along it, so the sky
        // reaches the point only through the openings the rays find (the composite adds no sky of its own)
        l = rt_sky_radiance(d);
// sf:end
        open = 1.0;
        if (h.hit) {
// lp:lc-radio-hit-begin
// sf:RADIANCE_CACHE+
            let rc_hit_p = o + d * h.t;
            let rc_mb = rc_sample_irradiance(rc_hit_p, h.n, -d);
            let rc_w = clamp(rc_mb.a, 0.0, 1.0);
// sf:DYNAMIC_LIGHTING+
            let hit_sky_eff = 0.0;
// sf:RADIANCE_CACHE&!DYNAMIC_LIGHTING+
            let hit_sky_eff = rt.params.z * (1.0 - rc_w);
// sf:RADIANCE_CACHE-
            let hit_sky_eff = rt.params.z;
// sf:end
// sf:RT_REFINE-
            l = rt_hit_light(h, o, d, hit_sky_eff, 2.0 * rt.fwd.w);
// sf:RT_REFINE&!SURFACE_LIGHTING+
            l = rt_hit_light(h, o, d, hit_sky_eff, 2.0 * rt.fwd.w, 0.55);
// sf:RT_REFINE&SURFACE_LIGHTING+
            // A sampled emitter has the same radiance on glossy and diffuse paths.
            // The irradiance firefly limit below still applies.
            l = rt_hit_light(h, o, d, hit_sky_eff, 2.0 * rt.fwd.w, 1.0);
// sf:end
// sf:RADIANCE_CACHE+
            if ((h.flags & RT_HF_WATER) == 0u) {
                let rc_albedo = clamp(h.albedo, vec3<f32>(0.0), vec3<f32>(0.92));
                l = l + rc_mb.rgb * (rc_albedo / LK_PI) * (0.85 * rc_w);
            }
// sf:end
// lp:lc-radio-hit-end
            // (`--true-sources`) the sky through a crown (rt_scene.wgsl `rt_crown_sky`)
// sf:LIGHT_FIELD+
            l = l + rt_sky_radiance(d) * rt_crown_sky(o, d, rt.fwd.w, h.flags);
// sf:end
            open = 0.0;
// sf:ENCLOSED_LIGHT+
        } else {
            let escape = rt_escape(world);
            l = escape.rgb + l * escape.a;
            open = escape.a;
// sf:end
        }
// lp:cache-resolve
    }
// sf:HOUSE_CYCLES_PBR_ALL&INTERIOR_VOLUMES_ALL+
    // (`--house-cycles-pbr`) Boost indoor diffuse 1st-bounce & local-light/emissive indirect
    // return (1.45x on surface hits inside active InteriorVolumes; firefly-clamped by `gi_cap`
    // below) so sunlit oak floors and warm fireplace/under-cabinet practicals visibly bounce
    // warm indirect light onto white plaster walls and ceilings.
    if (!TRUE_SOURCES && open < 0.5) {
        let hc_in_iv = smoothstep(0.05, 0.35, rt_iv_eval(world).weight);
        if (hc_in_iv > 0.001) {
            l = l * mix(1.0, 1.45, hc_in_iv);
        }
    }
// sf:end
// lp:importance
    // Importance-sampled irradiance estimate: (dot(n, d) / p_mix(d)) * radiance
    // (reduces to pi * radiance for pure cosine sampling), soft-clamped relative
    // to exposure to eliminate single-ray bounce fireflies.
    var irr = l * inv_pdf;
// st:SCREEN_TRACE+
    open = clamp(open * (inv_pdf / LK_PI), 0.0, 1.5);
// st:end
// lp:limit
// sf:!RT_REFINE&!LIGHT_FIELD+
    let gi_cap = 14.0 / max(look.key.w, 0.1);
// sf:RT_REFINE&!LIGHT_FIELD+
    let gi_cap = 18.0 / max(look.key.w, 0.1); // (`--rt-refine`) room for the emissive surfaces' light
// sf:LIGHT_FIELD+
    // (`--light-field`) a bound in the world's units, the cache's own (radiance_cache.wgsl
    // `rc_limit_hit`, x pi for irradiance), not the eye's exposure: in a tunnel the exposure is
    // ~100x the street's, and an exposure-scaled cap clipped the daylight a sunlit wall outside
    // sends in to a quarter. A sunlit diffuse hit stays below it (albedo x the sun's irradiance).
    let gi_cap = LK_PI * max(6.0, lk_luma(look.key.xyz));
// sf:end
    let gi_lum = lk_luma(irr);
// sf:LIGHT_FIELD-
    if (!TRUE_SOURCES && gi_lum > gi_cap) {
// sf:LIGHT_FIELD+
    // (`--light-field`) the cap is for a hit's firefly: an escaping ray's sky is bounded and stays whole
    if (!TRUE_SOURCES && lf_hit && gi_lum > gi_cap) {
// sf:end
        irr = irr * (gi_cap / max(gi_lum, 1e-5));
    }
// lp:store
// lp:receiver-route
// sf:SURFACE_LIGHTING+
    let y = lk_luma(irr);
    let weight = rt_broad_weight(n, normalize(-c.xyz), d, textureLoad(rt_gb_finish, px, 0).a);
    textureStore(rt_out_c, hp, vec4f(y * weight, y, 0., 0.));
// sf:end
    textureStore(rt_out_a, hp, vec4<f32>(irr, open));
    textureStore(rt_out_b, hp, vec4<f32>(n, vd));
}

// ---------------------------------------------------------------------------
// sf:STABLE_INDIRECT+
// Suppress isolated positive excursions of the proposed temporal mean.
// The same gain in all channels retains the hue of the incoming change.
// A luminance floor keeps a weak channel from pinning the others.
fn rt_indirect_weight(prior: vec3f, proposed: vec3f, frames: f32) -> f32 {
    let y = dot(prior, vec3f(.2126, .7152, .0722));
    if (frames < 4. || y <= 1e-6) { return 1.; }
    let scale = max(prior, vec3f(max(.125 * y, 1e-5)));
    let rise = (proposed - prior) / scale;
    let peak = max(rise.x, max(rise.y, rise.z));
    // A sample that would double a settled channel can move the mean
    // a tenth of its value. Ordinary variation and darkening pass through.
    return max(1. - smoothstep(.10, 1., peak), .10 / max(.10, peak));
}
// sf:end

// Stage 2: temporal. In: a this frame's sample, b this frame's normal and
// depth, c the previous frame's, d the previous history, e its moments
// (frame count, the guide's mean and mean square). Out: a the history, b the
// moments.
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn rt_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rt.size.x || gid.y >= rt.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    var cur = textureLoad(rt_in_a, hp, 0);
    var empty_frames = 0.;
    let g = textureLoad(rt_in_b, hp, 0);
    if (g.w < 0.0) {
        textureStore(rt_out_a, hp, vec4<f32>(0.0));
        textureStore(rt_out_b, hp, vec4<f32>(0.0));
        textureStore(rt_out_sky, hp, vec4f(0.));
        return;
    }
// sf:SURFACE_LIGHTING+
    var angular = textureLoad(rt_direction, hp, 0).xy;
    var old_angular = vec2f(0.);
    var angular_support = 0.;
    let finish = clamp(textureLoad(rt_gb_finish, hp * 2, 0).a, 0.5, 1.);
// sf:end
// sf:STABLE_INDIRECT+
    // Keep the accepted, reprojected estimate before the neighbourhood
    // clamp. A probe shared by all nine neighbours can fool that clamp.
    var prior_light = vec4f(0.);
// sf:end
    var hist = vec4<f32>(0.0);
    var mom = vec4<f32>(0.0);
    if (rt.prev_cam.w > 0.5) {
        let c = rt_pos(hp * 2);
        let world = c.xyz + rt.cam.xyz;
// sf:INTERIOR_DAYLIGHT+
        // The half-size trace samples full pixel 2q, whose centre is 2q+.5.
        // Its previous texel coordinate is uv*halfSize-.25, not -.5.
        // A quarter-texel drift each frame transports a bright curtain into
        // an adjacent wall even when the eye and the light are stationary.
        let room_history = rt_iv_eval(world + g.xyz * .01).seal_sky > .5;
        let phase = select(.5, .25, room_history);
// sf:INTERIOR_DAYLIGHT-
        let phase = .5;
// sf:end
        let clip = rt.prev_vp * vec4<f32>(world, 1.0);
        if (clip.w > 1e-4) {
            let uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
            let dims = vec2<i32>(rt.size.xy);
// sf:DRS-
            let f = uv * vec2<f32>(dims) - phase;
            let base = vec2<i32>(floor(f));
            let fr = f - floor(f);
            let expect = dot(world - rt.prev_cam.xyz, rt.prev_fwd.xyz);
// sf:DRS+
            let packed_p = u32(max(rt.prev_fwd.w, 0.0) + 0.5);
            let pdims = select(dims, max(vec2<i32>(i32(packed_p & 4095u), i32(packed_p >> 12u)), vec2<i32>(1)), packed_p != 0u);
            let f = uv * vec2<f32>(pdims) - phase;
            let base = vec2<i32>(floor(f));
            let fr = f - floor(f);
            let expect = dot(world - rt.prev_cam.xyz, rt.prev_fwd.xyz);
// sf:end
// sf:RT_REFINE+
            let z_tol = 0.03 * expect + min(0.10, 0.02 * expect + 0.008); // (`--rt-refine`) tighter up close
// sf:end
// lp:filter let lp_center = clamp(vec2i(floor(f + .5)), vec2i(0), dims - 1);
// lp:filter let lp_reuse = lp_history_supported(uv, lp_center, rt.size.zw);
            var wsum = 0.0;
            for (var k = 0; k < 4; k++) {
// lp:filter if (!lp_reuse) { break; }
                let o = vec2<i32>(k & 1, k >> 1);
                let q = base + o;
// sf:DRS-
                if (any(q < vec2<i32>(0)) || any(q >= dims)) {
// sf:DRS+
                if (any(q < vec2<i32>(0)) || any(q >= pdims)) {
// sf:end
                    continue;
                }
// lp:filter if (any(q != lp_center) && !lp_common(textureLoad(lp_support_prev, lp_center, 0).x, textureLoad(lp_support_prev, q, 0).x, rt.size.zw)) { continue; }
                let pg = textureLoad(rt_in_c, q, 0);
// sf:RT_REFINE-
                if (pg.w < 0.0 || abs(pg.w - expect) > 0.03 * expect + 0.1 || dot(pg.xyz, g.xyz) < 0.8) {
// sf:RT_REFINE+
                if (pg.w < 0.0 || abs(pg.w - expect) > z_tol || dot(pg.xyz, g.xyz) < 0.8) {
// sf:end
                    continue;
                }
// sf:INTERIOR_DAYLIGHT+
                // Reject parallel layers further apart than the projected
                // half-res footprint, allowing for a grazing tangent plane.
                if (room_history && abs(pg.w - expect) * abs(dot(g.xyz, normalize(world - rt.prev_cam.xyz)))
                    > max(.004, 3. * expect * look.ao_params.y)) { continue; }
// sf:end
                let bw = select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1);
                hist = hist + textureLoad(rt_in_d, q, 0) * bw;
                let prior = textureLoad(rt_in_e, q, 0);
// sf:SURFACE_LIGHTING-
                mom = mom + prior * bw;
// sf:SURFACE_LIGHTING+
                // Decode each tap before interpolation. The integer part is the
                // consecutive empty frame count, the fraction is half roughness.
                mom += vec4f(prior.xyz, floor(prior.w)) * bw;
                let keep = bw * lk_lobe_support(finish, 2. * fract(prior.w));
                old_angular += textureLoad(rt_previous_direction, q, 0).xy * keep;
                angular_support += keep;
// sf:end
                wsum = wsum + bw;
            }
            if (wsum > 0.05) {
                hist = hist / wsum;
                mom = mom / wsum;
// sf:STABLE_INDIRECT&INTERIOR_DAYLIGHT+
                if (room_history) { prior_light = vec4f(hist.rgb, mom.x); }
// sf:STABLE_INDIRECT&!INTERIOR_DAYLIGHT+
                if (rt_iv_eval(world + g.xyz * .01).seal_sky > .5) { prior_light = vec4f(hist.rgb, mom.x); }
// sf:end
// sf:SURFACE_LIGHTING+
                old_angular /= max(angular_support, 1e-6);
                var angles = vec2f(0.);
                var current_support = 0.;
// sf:end
                // 3x3 variance-guided neighborhood clamp to prevent disocclusion ghosting & firefly trails.
                var m1 = vec4<f32>(0.0);
                var m2 = vec4<f32>(0.0);
                var cnt = 0.0;
// sf:RT_REFINE+
                let n_ztol = 0.06 * g.w + min(0.25, 0.04 * g.w + 0.015);
// sf:end
                for (var dy = -1; dy <= 1; dy++) {
                    for (var dx = -1; dx <= 1; dx++) {
                        let nq = clamp(hp + vec2<i32>(dx, dy), vec2<i32>(0), dims - 1);
// lp:filter if (any(nq != hp) && !lp_common(textureLoad(lp_support_in, hp, 0).x, textureLoad(lp_support_in, nq, 0).x, rt.size.zw)) { continue; }
                        let ng = textureLoad(rt_in_b, nq, 0);
// sf:RT_REFINE-
                        if (ng.w >= 0.0 && abs(ng.w - g.w) < 0.06 * g.w + 0.25 && dot(ng.xyz, g.xyz) > 0.75) {
// sf:RT_REFINE+
                        if (ng.w >= 0.0 && abs(ng.w - g.w) < n_ztol && dot(ng.xyz, g.xyz) > 0.75) {
// sf:end
// sf:INTERIOR_DAYLIGHT+
                            if (room_history && abs(dot(rt_ray_rel(nq, ng.w) - c.xyz, g.xyz))
                                > max(.004, 2. * g.w * look.ao_params.y)) { continue; }
// sf:end
                            let s = textureLoad(rt_in_a, nq, 0);
                            m1 = m1 + s;
// sf:SURFACE_LIGHTING+
                            let keep = lk_lobe_support(finish, textureLoad(rt_gb_finish, nq * 2, 0).a);
                            angles += textureLoad(rt_direction, nq, 0).xy * keep;
                            current_support += keep;
// sf:end
                            m2 = m2 + s * s;
                            cnt = cnt + 1.0;
                        }
                    }
                }
                if (cnt >= 3.0) {
                    let mean = m1 / cnt;
// sf:SURFACE_LIGHTING+
                    let previous = hist;
                    // The moments describe spatial means, each from up to
                    // nine rays. Scale variance to single-ray support before
                    // deciding that a dark footprint really observed darkness.
                    let spread = max(0., mom.z - mom.y * mom.y);
                    let sparse = spread * cnt > mom.y * mom.y;
                    let edited = rt_changed_near(world, g.xyz, rt.fwd.w);
                    if (cnt >= 6.) {
                        if (lk_luma(mean.rgb) <= 1e-6 && sparse) {
                            empty_frames = min(6., floor(mom.w + 0.5) + 1.);
                            if (edited && !rt_has_lit_neighbor(hp, g, rt_in_a, rt_in_b, rt_gb_finish, -1.)) {
                                empty_frames = 6.;
                            }
                        }
                        // An eight-frame history of spatial estimates already
                        // covers 48–72 samples. A 24-frame EMA retained 36%
                        // of the previous illumination even after 24 frames.
                        // The light can move during an edit. Shorten the history
                        // there and start a new estimate when the source appears.
                        let limit = select(7., select(3., 0., mom.y <= 1e-6), edited);
                        mom.x = min(mom.x, limit);
                        cur = vec4f(mean.rgb, cur.a);
                        angular = angles / max(current_support, 1.);
                    }
// sf:end
                    let sigma = sqrt(max(m2 / cnt - mean * mean, vec4<f32>(0.0)));
                    hist = clamp(hist, max(mean - sigma * 2.75, vec4<f32>(0.0)), mean + sigma * 2.75);
// sf:SURFACE_LIGHTING+
                    if (empty_frames > 0. && empty_frames < 6.) {
                        hist = vec4f(previous.rgb, hist.a);
                    } else if (empty_frames >= 6.) {
                        mom = vec4f(0.);
                    }
// sf:end
                }
            } else {
                hist = vec4<f32>(0.0);
                mom = vec4<f32>(0.0);
            }
        }
    }
    let n = min(mom.x + 1.0, rt.params.w);
// sf:SURFACE_LIGHTING+
    let reuse = select(1., 1. / n, angular_support > 0.05);
    let moment = mix(old_angular, angular, reuse);
    textureStore(rt_out_c, hp, vec4f(moment, 0., 0.));
    empty_frames += 0.5 * finish;
// sf:end
    let sky_luma = lk_luma(rt_sh(g.xyz) * (look.ambient.w * look.env_class.x));
    textureStore(rt_out_sky, hp, vec4f(sky_luma));
// sf:STABLE_INDIRECT+
    if (prior_light.a >= 3. && n >= 4.) {
        let proposed = mix(hist.rgb, cur.rgb, 1. / n);
        let keep = rt_indirect_weight(prior_light.rgb, proposed, n);
        hist = vec4f(mix(prior_light.rgb, hist.rgb, keep), hist.a);
        cur = vec4f(mix(prior_light.rgb, cur.rgb, keep), cur.a);
    }
// sf:end
    let gs = rt_guide(cur, sky_luma);
    textureStore(rt_out_a, hp, mix(hist, cur, 1.0 / n));
    textureStore(rt_out_b, hp, vec4<f32>(n, mix(mom.yz, vec2<f32>(gs, gs * gs), 1.0 / n), empty_frames));
}

// ---------------------------------------------------------------------------
// Stage 3: a-trous. In: a the history (or the previous pass), b this frame's
// normal and depth, c this frame's moments. rt_step: x the step, y 1 on the
// last pass, z the pass. Out: a the filtered result; the last pass also
// writes c, the view depth (RT_NONE where there is no result).
// ---------------------------------------------------------------------------

// A viewport boundary has no geometry. Fade a tap in over one sample
// spacing as it becomes visible. Count plane coverage separately from
// confidence so a new wall doesn't look like an occluder.
fn rt_room_tap(q: vec2i, dims: vec2i, stride: i32, young: f32, age: f32) -> vec2f {
    let edge = min(q, dims - 1 - q);
    let visible = smoothstep(0., f32(stride), f32(min(edge.x, edge.y)) + .5);
    let support = clamp(age, 1., 8.) / 8.;
    return vec2f(mix(1., visible, young), mix(1., support, young));
}

fn rt_ray_rel(hp: vec2<i32>, vd: f32) -> vec3<f32> {
    // the camera-relative point at view depth vd along this texel's ray.
    let dims = vec2<f32>(rt.size.zw);
    let uv = (vec2<f32>(hp * 2) + 0.5) / dims;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0);
    let w = look.inv_view_proj * ndc;
    let dir = w.xyz / w.w;
    return dir * (vd / max(dot(dir, rt.fwd.xyz), 1e-6));
}

// sf:TRANSPORT_FAST+
// An 8x8 group covers one residue class of the filter stride. Its 64
// overlapping 5x5 stencils contain only 12x12 distinct samples, even on
// the third pass. Cache their f32 position and irradiance guide once.
struct RtFilterSample {
    surface: vec4f,
    light: vec4f,
    point_guide: vec4f,
}
var<workgroup> rt_filter_tile: array<RtFilterSample, 144>;

fn rt_filter_sample(q: vec2i) -> RtFilterSample {
    let g = textureLoad(rt_in_b, q, 0);
    let c = textureLoad(rt_in_a, q, 0);
    return RtFilterSample(g, c, vec4f(rt_ray_rel(q, g.w), rt_guide(c, textureLoad(rt_in_sky, q, 0).x)));
}

fn rt_filter_origin(group: vec2u, stride: u32) -> vec2i {
    let s = vec2u(stride);
    return vec2i((group / s) * s * 8u + group % s);
}
// sf:end

@compute @workgroup_size(8, 8)
fn rt_atrous(@builtin(global_invocation_id) gid: vec3<u32>) {
// sf:TRANSPORT_FAST+
    let group = gid.xy / 8u;
    let lane = vec2i(gid.xy % 8u);
    let stride = max(rt_step.x, 1u);
    // The dispatch is unchanged. A partial group of residues at either
    // border uses the direct path, so no padding or out-of-frame work.
    let tiled = rt_step.x != 0u && all((group / stride + vec2u(1u)) * stride <= rt.size.xy / 8u);
    var hp = vec2i(gid.xy);
    if (tiled) {
        let origin = rt_filter_origin(group, stride);
        hp = origin + lane * i32(stride);
        for (var j = lane.y * 8 + lane.x; j < 144; j += 64) {
            let q = origin + (vec2i(j % 12, j / 12) - vec2i(2)) * i32(stride);
            if (all(q >= vec2i(0)) && all(q < vec2i(rt.size.xy))) {
                rt_filter_tile[j] = rt_filter_sample(q);
            }
        }
    }
    workgroupBarrier();
// sf:TRANSPORT_FAST-
    let hp = vec2<i32>(gid.xy);
// sf:end
    if (any(vec2u(hp) >= rt.size.xy)) {
        return;
    }
    let last = rt_step.y == 1u;
    let g0 = textureLoad(rt_in_b, hp, 0);
    let c0 = textureLoad(rt_in_a, hp, 0);
    if (g0.w < 0.0) {
        textureStore(rt_out_a, hp, vec4<f32>(0.0));
        if (last) {
            textureStore(rt_out_c, hp, vec4<f32>(RT_NONE));
        }
        return;
    }
// lp:filter let lp_local = textureLoad(lp_support_in, hp, 0).x;
// lp:filter let lp_ownership = textureLoad(lp_support_in, hp, 0).y;
    let step = i32(rt_step.x);
    if (step == 0) {
        textureStore(rt_out_a, hp, c0);
        if (last) {
// sf:SURFACE_LIGHTING+
            let ratio = rt_direction_ratio(textureLoad(rt_direction, hp, 0).xy);
            textureStore(rt_out_c, hp, vec4f(g0.w, ratio, 0., 0.));
// sf:SURFACE_LIGHTING-
            textureStore(rt_out_c, hp, vec4<f32>(g0.w));
// sf:end
        }
        return;
    }
    let dims = vec2<i32>(rt.size.xy);
    let p0 = rt_ray_rel(hp, g0.w);
    // the plane tolerance grows with the depth and the step (a texel's footprint).
// sf:RT_REFINE-
    let tol = rt.fade.w * (1.0 + 0.02 * g0.w) * f32(step);
// sf:RT_REFINE+
    // (`--rt-refine`) and tightens near the camera (shelves, bottles, sills)
    let tol = min(rt.fade.w, max(0.012, g0.w * 0.035)) * (1.0 + 0.02 * g0.w) * f32(step);
// sf:end
    // the guide's stop: its history's standard deviation (3 x 3 mean of the
    // variance), shrinking as the passes average (as a filtered variance would);
    // a short history (few frames) stops on the value alone, loosely.
    var var3 = 0.0;
    var n0 = 0.0;
    for (var k = 0; k < 9; k++) {
        let q = clamp(hp + vec2<i32>(k % 3 - 1, k / 3 - 1), vec2<i32>(0), dims - 1);
// lp:filter if (any(q != hp) && !lp_common(lp_local, textureLoad(lp_support_in, q, 0).x, rt.size.zw)) { continue; }
        let m = textureLoad(rt_in_c, q, 0);
        var3 = var3 + max(m.z - m.y * m.y, 0.0);
        if (k == 4) {
            n0 = m.x;
        }
    }
    let i0 = rt_guide(c0, textureLoad(rt_in_sky, hp, 0).x);
    let sd = sqrt(var3 / 9.0) / (1.0 + f32(rt_step.z));
    let young = 1.0 - lk_smooth(1.0, 6.0, n0);
// st:SCREEN_TRACE+
    // Variance-guided spatial kernel adaptation: widen the filter kernel in
    // high-variance noisy regions (dark interiors, freshly disoccluded pixels)
    // while keeping crisp contact edges in converged low-variance regions.
    let local_var = max(var3 / 9.0, 0.0);
    let rel_sd = sqrt(local_var) / max(i0, 0.02);
    let noise_level = clamp(max(lk_smooth(0.15, 0.85, rel_sd), young), 0.0, 1.0);
    let kern_sharp = array<f32, 5>(0.02, 0.20, 0.56, 0.20, 0.02);
    let kern_wide = array<f32, 5>(0.16, 0.22, 0.24, 0.22, 0.16);
    var kern = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);
    for (var ki = 0; ki < 5; ki++) {
        kern[ki] = mix(kern_sharp[ki], kern_wide[ki], noise_level);
    }
    let tol_eff = tol * mix(0.80, 1.15, noise_level);
    let luma_floor_eff = mix(0.06, 0.14, noise_level);
    let lstop = RT_LUMA_SIGMA * sd + (luma_floor_eff + young) * max(i0, 1e-3);
// st:SCREEN_TRACE-
    let kern = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);
    let tol_eff = tol;
    let lstop = RT_LUMA_SIGMA * sd + (RT_LUMA_FLOOR + young) * max(i0, 1e-3);
// st:end
// sf:SURFACE_LIGHTING+
    var direction_sum = vec2f(0.);
    // The final pass reads the angular moments directly. The finish
    // travels with them in the existing full-precision history target.
    let finish = 2. * fract(textureLoad(rt_in_c, hp, 0).w);
// sf:end
    var sum = vec4<f32>(0.0);
    var wsum = 0.0;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let q = hp + vec2<i32>(dx, dy) * step;
            if (any(q < vec2<i32>(0)) || any(q >= dims)) {
                continue;
            }
// lp:filter if (any(q != hp) && !lp_common(lp_local, textureLoad(lp_support_in, q, 0).x, rt.size.zw)) { continue; }
// sf:TRANSPORT_FAST+
            var sample_q: RtFilterSample;
            if (tiled) {
                sample_q = rt_filter_tile[(lane.y + 2 + dy) * 12 + lane.x + 2 + dx];
            } else {
                sample_q = rt_filter_sample(q);
            }
            let gq = sample_q.surface;
            let pq = sample_q.point_guide.xyz;
            let cq = sample_q.light;
            let iq = sample_q.point_guide.w;
// sf:TRANSPORT_FAST-
            let gq = textureLoad(rt_in_b, q, 0);
// sf:end
            if (gq.w < 0.0) {
                continue;
            }
            let wn = pow(max(dot(g0.xyz, gq.xyz), 0.0), rt.fade.z);
// sf:TRANSPORT_FAST-
            let pq = rt_ray_rel(q, gq.w);
            let cq = textureLoad(rt_in_a, q, 0);
            let iq = rt_guide(cq, textureLoad(rt_in_sky, q, 0).x);
// sf:end
            let dist = abs(dot(pq - p0, g0.xyz));
            let wp = exp(-dist / tol_eff);
// sf:SURFACE_LIGHTING-
            let wl = select(exp(-abs(iq - i0) / lstop), 1.0, TRUE_SOURCES && step == 1);
// sf:SURFACE_LIGHTING+
            // After disocclusion or a lighting edit, a single dark sample
            // has zero variance. Do not let it reject all of its lit peers.
            let wl = select(exp(-abs(iq - i0) / max(lstop, young * 4. * max(i0, iq))), 1.0, TRUE_SOURCES && step == 1);
// sf:end
            let w = kern[dx + 2] * kern[dy + 2] * wn * wp * wl;
            sum = sum + cq * w;
// sf:SURFACE_LIGHTING+
            if (last) {
                let adjacent = 2. * fract(textureLoad(rt_in_c, q, 0).w);
                direction_sum += textureLoad(rt_direction, q, 0).xy * (w * lk_lobe_support(finish, adjacent));
            }
// sf:end
            wsum = wsum + w;
        }
    }
    let r = select(c0, sum / wsum, wsum > 1e-6);
    textureStore(rt_out_a, hp, r);
    if (last) {
// sf:SURFACE_LIGHTING+
        textureStore(rt_out_c, hp, vec4f(g0.w, rt_direction_ratio(direction_sum), 0., 0.));
// sf:SURFACE_LIGHTING-
        textureStore(rt_out_c, hp, vec4<f32>(g0.w));
// sf:end
    }
}
