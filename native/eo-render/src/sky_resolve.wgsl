// the resolve (appended to look_common.wgsl). One full-screen pass from
// the HDR scene to the resolved HDR frame: the atmosphere volume composited by
// depth (a bilateral upsample of the half-resolution result), then temporal
// anti-aliasing: the history reprojected by the moving agents' own motion
// (the velocity target) or else by the camera's motion and the depth,
// 5-tap Catmull-Rom history, variance clipping in YCoCg against the 3 x 3
// neighbourhood, luminance-weighted blend. The result is the frame post
// tone-maps, the next frame's history, and the previous frame the wet
// ground's reflection reads.
//
// (`--cine-camera`, `SF_CAMERA` compiled in) its alpha carries the pixel's
// distance from the eye for the camera's depth of field: 2 + metres (the sky
// 65504; an alpha under 2 is a frame without it). Nothing else reads the
// alpha; compiled out it stays 1.
//
// (`--camera-resolve`, `SF_CAM_RESOLVE` compiled in; cine_post.rs
// `CAM_BIT_RESOLVE`) the frames accumulate in the unjittered image: the
// history is read where the camera's motion alone moved the pixel's point (not
// its jitter), the first frames after a cut are averaged evenly, and a still
// pixel's clipping box is `CAM_RESOLVE_GAMMA` deviations wide so coverage
// thinner than a pixel that the jitter moves (an edge, a wire, a frond's tip)
// accumulates. (A hole an alpha-tested canopy shows in every jitter phase is the
// material's, not the resolve's.)

/// (`--camera-resolve`) a still pixel's clipping box, in standard deviations of
/// its 3 x 3 neighbourhood (the model's: 1.25 still, 0.75 for a moving agent).
const CAM_RESOLVE_GAMMA: f32 = 2.0;

@group(0) @binding(0) var<uniform> look: Look;
@group(0) @binding(1) var<uniform> skyu: Sky;
@group(0) @binding(2) var rs_hdr: texture_2d<f32>;
@group(0) @binding(3) var rs_depth: texture_depth_2d;
@group(0) @binding(4) var rs_vol: texture_2d<f32>;
@group(0) @binding(5) var rs_volz: texture_2d<f32>;
@group(0) @binding(6) var rs_hist: texture_2d<f32>;
@group(0) @binding(7) var rs_vel: texture_2d<f32>;
@group(0) @binding(8) var rs_lin: sampler;
@group(0) @binding(9) var rs_trans: texture_2d<f32>; // the atmosphere's transmittance table
// (lighting, `--lit-fog`) the fog lit by the local lights (lit_fog.wgsl): the in-scatter from
// the eye to each froxel slice's far face, and [0] the frame it was integrated in.
@group(0) @binding(10) var rs_lit_fog_vol: texture_3d<f32>;
@group(0) @binding(11) var<storage, read> rs_lit_fog_state: array<u32>;
// sf:GLASS_REPROJECT+
// (`--glass-reproject`, opt-in, acts with `--glass-rt`) the RT G-buffer's normal (alpha 1 on architectural
// glass, rt_composite.wgsl) and the glass's traced mirror reflection (rt_reflect.wgsl
// `rr_trace_glass`: alpha the hit's distance from the pane, negative where nothing was traced),
// both at the scene's resolution; 1 x 1 stand-ins (alpha 0) without the trace this frame.
@group(0) @binding(12) var rs_gb_n: texture_2d<f32>;
@group(0) @binding(13) var rs_glass_refl: texture_2d<f32>;
// the transparent panes' own (`draw-blend-rt`, look.rs `BLEND_GLASS_RT_HOOK`): how far down the
// pixel's ray the reflection's mirror image lies, 0 where no pane traced this frame (a 1 x 1 stand-in without)
@group(0) @binding(14) var rs_glass_hit: texture_2d<f32>;

/// (`--glass-reproject`) Where a glass pixel's reflection was last frame (uv; -1 when the
/// pixel is not traced glass). A pane mirrors the point it reflects to an image on the eye's
/// ray, the hit's distance past the pane, and the reflection moves across the screen as that
/// image does, not as the pane (nor the room or wall behind a transparent one, whose depth the
/// pixel holds): reprojected by the depth alone the history of a street, a tree or a facade in
/// the window trailed behind the walk for the history's dozen frames. `rel` is the depth's
/// point from the eye (only its direction is used); the jitter is compensated as for the
/// camera's history.
fn rs_glass_prev_uv(p: vec2<i32>, uv: vec2<f32>, rel: vec3<f32>) -> vec2<f32> {
    // Rotation about the eye moves the pane and its mirror image together.
    // Skip the full-screen texture reads when there is no parallax.
    if (all(skyu.eye.xyz == skyu.prev_eye.xyz)) {
        return vec2<f32>(-1.0);
    }
    // a transparent pane (drawn over the opaque city, so the one seen), else the opaque glass's trace
    var dist = 0.0;
    if (all(vec2<u32>(p) < vec2<u32>(rs_active_dims(textureDimensions(rs_glass_hit))))) {
        dist = textureLoad(rs_glass_hit, p, 0).r;
    }
    if (!(dist > 0.0)) {
        // The G-buffer and reflection stand-ins are 1 x 1 on untraced frames.
        if (any(vec2u(p) >= textureDimensions(rs_gb_n)) || textureLoad(rs_gb_n, p, 0).a < 0.85) {
            return vec2f(-1.0);
        }
        let t = textureLoad(rs_glass_refl, p, 0).a;
        if (!(t > 0.0)) { return vec2f(-1.0); }
        dist = length(rel) + t;
    }
    let r = length(rel);
    if (!(r >= 1e-3)) { return vec2f(-1.0); }
    let img = skyu.eye.xyz + rel * (min(dist, 20000.0) / r);
    let pc = skyu.prev_vp * vec4<f32>(img, 1.0);
    let cc = skyu.vp * vec4<f32>(img, 1.0);
    if (pc.w <= 1e-4 || cc.w <= 1e-4) {
        return vec2<f32>(-1.0);
    }
    let puv = vec2<f32>(pc.x / pc.w * 0.5 + 0.5, 0.5 - pc.y / pc.w * 0.5);
    let cuv = vec2<f32>(cc.x / cc.w * 0.5 + 0.5, 0.5 - cc.y / cc.w * 0.5);
    return uv + (puv - cuv);
}

/// Compare the room and mirror histories in the same compressed colour space.
/// If neither explains the current frame, release the stale colour promptly
/// (a moving car or a newly revealed edge). Never pull a good room to the
/// reflection's position or vice versa.
fn rs_glass_match(h: vec3f, hv: vec3f, cur: vec3f) -> vec3f {
    let room = dot(h - cur, h - cur);
    let mirror = dot(hv - cur, hv - cur);
    let best = mix(h, hv, (room + 1e-6) / (room + mirror + 2e-6));
    let reject = smoothstep(0.0025, 0.04, min(room, mirror));
    return mix(best, cur, reject);
}

fn rs_glass_history(h: vec3<f32>, cur: vec3<f32>, prev_uv: vec2<f32>, g_uv: vec2<f32>, hist_dims: vec2<f32>) -> vec3<f32> {
    if (any(g_uv < vec2f(0.0)) || any(g_uv > vec2f(1.0))) { return h; }
    // Keep the regular five-tap reconstruction for the room. One bilinear
    // sample is enough for the second hypothesis, only when they diverge.
    let delta = (g_uv - prev_uv) * hist_dims;
    if (dot(delta, delta) < 0.0625 || dot(h - cur, h - cur) < 1e-5) { return h; }
    let hv = rs_ycocg(rs_tm(textureSampleLevel(rs_hist, rs_lin, g_uv, 0.0).rgb));
    return rs_glass_match(h, hv, cur);
}
// sf:end
// sf:TSR+
// (`--tsr`) previous frame's per-pixel temporal confidence (R) and thin-detail lock (G) (`Rg8Unorm`, native `out_size`).
@group(0) @binding(15) var rs_conf_prev: texture_2d<f32>;
// sf:end
// sf:MOTION_VECTORS+

/// (`--motion-vectors`, `EO_VEL_DEBUG=1`) Exposure-invariant false-color overlay of `rs_vel`
/// when `P5_BIT_VEL_DEBUG` (bit 8 = 256u) is set in `look.fog_color.w`:
/// dimmed monochrome scene base + vivid directional RGB for coherent velocity (`v.x <= 1000.0`)
/// + bright cyan for reactive water/rain masks (`1000.0 < v.x < 60000.0`).
fn rs_vel_debug(outc: vec3<f32>, p: vec2<i32>, dims: vec2<i32>) -> vec3<f32> {
    let mv_bits = u32(look.fog_color.w + 0.5);
    if ((mv_bits & 256u) == 0u) {
        return outc;
    }
    let dbg_s = 1.0 / max(look.key.w, 1e-4);
    let bg = vec3<f32>(lk_luma(outc) * 0.22);
    let vc = textureLoad(rs_vel, p, 0).xy;
    if (vc.x <= 1000.0) {
        let vpx = vc * vec2<f32>(dims);
        let mag = clamp(length(vpx) / 3.0, 0.0, 1.0);
        let dir_col = vec3<f32>(
            max(vpx.x, 0.0),
            max(vpx.y, 0.0),
            max(-vpx.x, 0.0) + max(-vpx.y, 0.0),
        );
        let dir_norm = dir_col / max(length(dir_col), 1e-4);
        return bg + (dir_norm * (0.20 + 0.95 * mag) + vec3<f32>(0.0, 0.22, 0.08)) * dbg_s;
    }
    if (vc.x > 1000.0 && vc.x < 60000.0) {
        let reactive = clamp((vc.x - 2000.0) * 0.001, 0.0, 1.0);
        let vis = select(0.0, mix(0.22, 1.0, sqrt(reactive)), reactive > 0.001);
        return bg + vec3<f32>(0.0, 0.72, 0.95) * vis * dbg_s;
    }
    return bg;
}

/// (`--motion-vectors`) Gentle variance-box tightening for reactive water/rain pixels:
/// quadratic in `reactive` so low-reactive grazing water keeps a wide static box (no
/// variance-clipping shimmer) while high-reactive rain streaks tighten cleanly.
fn rs_reactive_gamma(gamma: f32, reactive: f32) -> f32 {
    return mix(gamma, 0.85, reactive * reactive);
}

/// (`--motion-vectors`) Reactive TAA blend weight with isolated specular-firefly guard:
/// a 1-2 px bright outlier above its 3x3 box (`m1_y`, `sig9_y`) has z-score `sqrt((9-k)/k)`
/// (`~2.83` for 1 px, `~1.87` for 2 px), whereas coherent 3+ px rain streaks (at any wind
/// angle) and multi-pixel moving foam bands stay `<= sqrt(2) ~= 1.41`. Damping `reactive`
/// on isolated spikes and applying `anti_flicker` afterward prevents single-pixel white
/// specular fireflies on choppy grazing water without smearing rain streaks or foam.
fn rs_reactive_alpha(base_a: f32, min_a: f32, max_a: f32, reactive: f32, cur_y: f32, m1_y: f32, sig9_y: f32) -> f32 {
    let spike_ex = max(cur_y - m1_y, 0.0);
    let spike_z = spike_ex / max(sig9_y, 0.015);
    let spike_w = smoothstep(1.50, 2.05, spike_z) * smoothstep(0.025, 0.08, spike_ex);
    let react_eff = reactive * (1.0 - spike_w);
    let r_a = react_eff * (0.50 + 0.50 * react_eff);
    return max(base_a, mix(min_a, max_a, r_a));
}
// sf:end

@vertex
fn resolve_vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i32(vi & 1u) * 4 - 1);
    let y = f32(i32(vi >> 1u) * 4 - 1);
    return vec4<f32>(x, y, 0.0, 1.0);
}

/// Active scene sub-rect for DRS (`look.wb[0..1].w`, identical to `skyu.drs.xy`), falling back to
/// full allocated dimensions when DRS is compiled out or inactive.
fn rs_active_dims(alloc: vec2<u32>) -> vec2<i32> {
    var d = max(vec2<i32>(alloc), vec2<i32>(1));
// sf:DRS+
    if (look.wb[0].w > 0.5 && look.wb[1].w > 0.5) {
        d = clamp(vec2<i32>(i32(look.wb[0].w + 0.5), i32(look.wb[1].w + 0.5)), vec2<i32>(1), d);
    }
// sf:end
    return d;
}

fn rs_ycocg(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}

fn rs_rgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

/// Range compression for the blend (Karis 2014): weights 1 / (1 + luma).
fn rs_tm(c: vec3<f32>) -> vec3<f32> {
    return c / (1.0 + lk_luma(c));
}

fn rs_itm(c: vec3<f32>) -> vec3<f32> {
    return c / max(1.0 - lk_luma(c), 1e-4);
}
// sf:SSAA+

/// (`--ssaa` / `--render-scale > 1.0`) Mitchell-Netravali cubic reconstruction kernel
/// (`B = 1/3, C = 1/3`, support `[-2, 2]`): crisp supersample downsample with minimal ringing.
fn rs_mitchell(x_in: f32) -> f32 {
    let x = abs(x_in);
    if (x >= 2.0) {
        return 0.0;
    }
    let x2 = x * x;
    let x3 = x2 * x;
    if (x < 1.0) {
        return (7.0 * x3 - 12.0 * x2 + (16.0 / 3.0)) / 6.0;
    }
    return ((-7.0 / 3.0) * x3 + 12.0 * x2 - 20.0 * x + (32.0 / 3.0)) / 6.0;
}
// sf:end
// sf:TAAU|DRS+

/// Spatial Lanczos2 reconstruction kernel (`a = 2`, support `[-2, 2]`) used when
/// non-temporal modes (`CMAA2` / `Off`) upscale from `render_scale < 1.0`.
fn rs_lanczos2(x_in: f32) -> f32 {
    let x = abs(x_in);
    if (x < 1e-4) {
        return 1.0;
    }
    if (x >= 2.0) {
        return 0.0;
    }
    let px = 3.14159265 * x;
    return (sin(px) / px) * (sin(0.5 * px) / (0.5 * px));
}
// sf:end

/// Analytical marine-layer parameters matching `sky_volume.wgsl::vol_sf_marine_params`
/// and `lit_fog.wgsl` 1:1 (zero texture fetches, used only for thin-geometry fallback).
fn rs_sf_marine_params(xz: vec2<f32>) -> vec3<f32> {
    let mf_mode = skyu.cam_right.w;
    let base_top = skyu.cloud3.y;
    if (mf_mode < 0.5) {
        let off = smoothstep(-13000.0, -16000.0, xz.x);
        let sig0 = max(skyu.cloud3.x, 0.35 * skyu.cloud3.w * off);
        let top = select(base_top, base_top * 0.55, skyu.cloud3.x <= 0.0);
        return vec3<f32>(sig0, top, mix(70.0, 180.0, off));
    }
    let gdir = vec2<f32>(0.970725, -0.240192);
    let gp = xz - vec2<f32>(-7500.0, -5700.0);
    let along = dot(gp, gdir);
    let across = abs(dot(gp, vec2<f32>(-gdir.y, gdir.x)));
    let half_w = mix(1750.0, 3400.0, clamp(along / 9000.0, 0.0, 1.0));
    let gate = (1.0 - smoothstep(half_w * 0.45, half_w * 1.25, across))
        * smoothstep(-4500.0, -500.0, along)
        * (1.0 - smoothstep(4800.0, 10800.0, along));
    let ocean = smoothstep(-5800.0, -11200.0, xz.x);
    let d_tp = length((xz - vec2<f32>(-3500.0, 3100.0)) / vec2<f32>(2600.0, 2800.0));
    let d_mh = length((xz - vec2<f32>(-8000.0, -7600.0)) / vec2<f32>(2800.0, 2200.0));
    let dam = max(exp(-d_tp * d_tp), exp(-d_mh * d_mh));
    let lee = smoothstep(-2800.0, 1200.0, xz.x) * smoothstep(-4200.0, -1600.0, xz.y);
    if (mf_mode > 1.5) {
        let adv = clamp(max(ocean, max(gate * 0.95, 0.45 * exp(-d_tp * d_tp))), 0.0, 1.0);
        let spatial = mix(max(adv, 0.14), max(adv * 0.65, 0.14), lee * 0.75);
        return vec3<f32>(skyu.cloud3.x * spatial, base_top + 45.0 * dam - 35.0 * (1.0 - adv), mix(55.0, 95.0, 1.0 - adv));
    }
    if (skyu.cloud3.x > 0.0) {
        let adv = clamp(max(ocean, gate), 0.0, 1.0);
        return vec3<f32>(skyu.cloud3.x * mix(0.62, 1.15, adv), base_top + 35.0 * dam, mix(75.0, 60.0, adv));
    }
    let off = clamp(max(
        smoothstep(-11500.0, -15000.0, xz.x),
        (1.0 - smoothstep(1400.0, 3200.0, across))
            * smoothstep(-5000.0, -1200.0, along)
            * (1.0 - smoothstep(-200.0, 1600.0, along))
            * 0.55
    ), 0.0, 1.0);
    return vec3<f32>(0.40 * skyu.cloud3.w * off, base_top * 0.58, 140.0);
}

/// Smooth analytical aerial + marine fog fallback for thin full-resolution geometry
/// (bridge lattices, cables, poles, tree tips, tower spires) whose four half-res depth
/// texels all hit sky or far background (`agree < 0.05`). Prevents unfogged dark silhouettes
/// popping through dense fog without painting high-altitude sky clouds over foreground geometry.
fn rs_fallback_fog(dist: f32, ray: vec3<f32>) -> vec4<f32> {
    let eye = skyu.eye.xyz;
    let bits = skyu.flags.x;
    var L = vec3<f32>(0.0);
    var T = 1.0;

    // (1) Analytical marine-layer fog along the view ray up to `dist`.
    if (sky_on(bits, SKY_FOG) && (skyu.cloud3.x > 0.0 || skyu.cloud3.w > 0.0)) {
        let top_max = skyu.cloud3.y + skyu.cloud3.z + select(0.0, 45.0, skyu.cam_right.w >= 0.5);
        var t0 = 0.0;
        var t1 = 0.0;
        if (eye.y <= top_max) {
            t1 = select(1e9, (top_max - eye.y) / max(ray.y, 1e-4), ray.y > 1e-4);
        } else if (ray.y < -1e-4) {
            t0 = (top_max - eye.y) / ray.y;
            t1 = 1e9;
        }
        t1 = min(min(t1, dist), t0 + 9000.0);
        if (t1 > t0) {
            let vol_l = select(look.key_dir.xyz, skyu.beam.yzw, lk_lx_on(LX_BIT_SMOOTH_TIME));
            let cos_sun = dot(ray, vol_l);
            let shade = mix(1.0, skyu.cloud1.w, clamp((skyu.cloud0.z - 0.75) / 0.2, 0.0, 1.0));
            let dt = (t1 - t0) / 3.0;
            for (var i = 0; i < 3; i = i + 1) {
                let t = t0 + (f32(i) + 0.5) * dt;
                let p = eye + ray * t;
                let mp = rs_sf_marine_params(p.xz);
                if (mp.x > 0.0) {
                    let sig = mp.x * smoothstep(mp.y - skyu.fog2.x, mp.y - skyu.fog2.x - mp.z, p.y);
                    if (sig > 1e-6) {
                        let below = max(mp.y - skyu.fog2.x - p.y, 0.0);
                        let tau_s = sig * below / max(vol_l.y, 0.035);
                        let ms = exp(-tau_s) * (0.2 * sky_hg(cos_sun, 0.97) + 0.8 * sky_cloud_phase(cos_sun, 1.0))
                            + 0.42 * exp(-0.3 * tau_s) * sky_cloud_phase(cos_sun, 0.5)
                            + 0.1764 * exp(-0.09 * tau_s) * sky_cloud_phase(cos_sun, 0.25);
                        let sun = skyu.sun_rad.xyz * ms * 2.5 * shade;
                        let fr = clamp(1.0 - below / 250.0, 0.0, 1.0);
                        var extra_a = vec3<f32>(0.0);
                        if (skyu.amb_top.w > 0.0) {
                            extra_a = SKY_CITY_BASE_RGB * (skyu.amb_top.w * (1.0 - smoothstep(4500.0, 9500.0, length(p.xz - SKY_CITY_CENTRE))));
                        }
                        let amb = (mix(skyu.amb_base.xyz, skyu.amb_top.xyz, fr) + extra_a) * (0.45 + 0.55 * fr);
                        let a = 1.0 - exp(-sig * dt);
                        L = L + T * (sun + amb) * a;
                        T = T * (1.0 - a);
                    }
                }
            }
        }
    }

    // (2) Analytical aerial perspective + weather fog veil up to `dist`.
    if (skyu.atmo2.x > 0.5 && dist < 1e8) {
        let dh = ray.y * dist;
        let dens = sky_path_density(dh) * sky_above_bank(eye.y, dh, skyu.cloud3.y - skyu.fog2.x + 25.0, select(0.0, skyu.lamps.w, skyu.cloud3.x > 0.0002));
        let ray_e = AT_RAY * 0.001 * exp(-max(eye.y + 0.5 * dh, 0.0) / 8000.0);
        // (`--spectral-air`) the aerosol by its Angstrom law in each channel, as the volume's
        let spec_air = rs_spectral_air_on();
        var tau = (ray_e + select(vec3<f32>(skyu.atmo3.y * dens), skyu.atmo3.y * dens * skyu.atmo_s.rgb, spec_air)) * dist;
// sf:AIR_LENS+
        // (`--air-lens`) the city's aerosol layer the volume carries (`RS_AIR_URBAN_*`), so a
        // pole or a cable whose texels all missed it takes the haze its neighbours took
        if (SF_CINEMATIC && sky_on(skyu.flags.x, SKY_CINEMATIC) && skyu.atmo_m.w > 0.5) {
            let du = rs_air_mean_exp(max(eye.y, 0.0) * 0.001, max(eye.y + dh, 0.0) * 0.001, RS_AIR_URBAN_H_KM);
            tau = tau + RS_AIR_URBAN_EXT_KM * du * skyu.atmo_s.rgb * (dist * 0.001);
        }
// sf:end
        let tl = dot(exp(-tau), vec3<f32>(0.2126, 0.7152, 0.0722));
        let dh_dir = normalize(vec3<f32>(ray.x, max(abs(ray.y), 0.03), ray.z));
        let dome = lk_sky_dome(dh_dir);
        let has_veil = skyu.atmo3.x > 0.0;
        // (`--spectral-air`) the in-scatter per channel, 1 - T(lambda) (sky_volume.wgsl `vol_aerial`)
        var ins_w = vec3<f32>(1.0 - tl);
        if (spec_air) {
            ins_w = rs_spectral_air_ins(exp(-tau), tl);
        }
        var ap_rgb = dome * ins_w;
        var ap_a = tl;
        if (has_veil) {
            let ptop = skyu.cloud0.y;
            let y1 = eye.y + dh;
            let lo_y = min(eye.y, y1);
            let hi_y = max(eye.y, y1);
            let inside = select(clamp((ptop - lo_y) / max(hi_y - lo_y, 1e-3), 0.0, 1.0), 1.0, hi_y <= ptop);
            let veil_k = select(1.0, mix(1.0, 0.35, clamp(skyu.cloud3.x / 0.00435, 0.0, 1.0)), skyu.cam_right.w >= 0.5);
            let wv = skyu.atmo3.x * veil_k * (1.0 - exp(-3.0 * dist * inside / max(skyu.atmo3.w, 1.0)));
            let cw0 = mix(skyu.amb_base.xyz, skyu.amb_top.xyz, 0.5) * 0.9;
            let cl = lk_luma(dome);
            let colw = mix(cw0, vec3<f32>(cl) * vec3<f32>(0.98, 1.0, 1.02), 0.7) * 0.6;
            let colc = mix(dome, colw, skyu.atmo3.x);
            // (`--spectral-air`) under a veiling deck its grey light takes the clear air's share as before
            ins_w = mix(ins_w, vec3<f32>(1.0 - tl), clamp(skyu.atmo3.x, 0.0, 1.0));
            ap_rgb = colc * ins_w * (1.0 - wv) + colw * wv;
            ap_a = tl * (1.0 - wv);
        }
        L = ap_rgb + ap_a * L;
        T = T * ap_a;
    }

    // (3) Night city skyglow veil over distant thin geometry.
    if (skyu.amb_top.w > 0.0) {
        let veil = 1.0 - exp(-dist / 9000.0);
        L = L + sky_city_glow(ray, eye, skyu.amb_top.w) * veil * 0.4 * mix(1.0, T, 0.5);
    }

    return vec4<f32>(max(L, vec3<f32>(0.0)), clamp(T, 0.0, 1.0));
}

/// (`thin_fog`) The volume for a pixel its four texels do not stand for. Sky: the nearest sky texels round it (its
/// radiance is the volume's alone). A thing: the air's own colour (what the volume adds over what it takes away at a
/// texel behind it; at a sky texel all of it) over the air's depth to the thing, which is the texel's depth scaled by
/// the analytical depths at the two distances, so the thing stands in the same fog as what is round it.
fn rs_thin_volume(b: vec2<i32>, vd: vec2<i32>, dist: f32, ray: vec3<f32>, plain: vec4<f32>) -> vec4<f32> {
    var sky = vec4<f32>(0.0);
    var sky_n = 0.0;
    var behind = vec4<f32>(0.0);
    var behind_z = 0.0;
    var behind_n = 0.0;
    let reach = select(2, 5, dist < 0.0);
    for (var r = 0; r < reach; r = r + 1) {
        for (var y = -r; y <= r + 1; y = y + 1) {
            for (var x = -r; x <= r + 1; x = x + 1) {
                if (r > 0 && x > -r && x < r + 1 && y > -r && y < r + 1) {
                    continue; // the inner texels are done
                }
                let p = clamp(b + vec2<i32>(x, y), vec2<i32>(0), vd - 1);
                let z = textureLoad(rs_volz, p, 0).r;
                let v = textureLoad(rs_vol, p, 0);
                if (z < 0.0) {
                    sky = sky + v;
                    sky_n = sky_n + 1.0;
                } else if (dist >= 0.0 && z > dist && v.a < 0.985) {
                    behind = behind + v;
                    behind_z = behind_z + z;
                    behind_n = behind_n + 1.0;
                }
            }
        }
        if (behind_n > 0.0 || sky_n > 0.0) {
            break;
        }
    }
    if (dist < 0.0) {
        return select(plain, sky / max(sky_n, 1.0), sky_n > 0.0);
    }
    let own = rs_fallback_fog(dist, ray);
    if (behind_n > 0.0) {
        let v = behind / behind_n;
        let far = rs_fallback_fog(behind_z / behind_n, ray);
        let k = clamp(log(clamp(own.a, 1e-4, 0.9999)) / log(clamp(far.a, 1e-4, 0.9999)), 0.0, 1.0);
        let t = pow(clamp(v.a, 1e-4, 1.0), k);
        return vec4<f32>(v.rgb * ((1.0 - t) / max(1.0 - v.a, 1e-3)), t);
    }
    if (sky_n > 0.0) {
        return vec4<f32>(sky.rgb / sky_n * (1.0 - own.a), own.a);
    }
    return own;
}

/// The volume at a full-resolution pixel: four half-resolution texels,
/// bilinear x depth agreement.
fn rs_volume(uv: vec2<f32>, dist: f32, ray: vec3<f32>) -> vec4<f32> {
    let vd = rs_active_dims(textureDimensions(rs_vol));
    let hv = uv * vec2<f32>(vd) - 0.5;
    let b = vec2<i32>(floor(hv));
    let f = fract(hv);
    var acc = vec4<f32>(0.0);
    var wsum = 0.0;
    var agree = 0.0; // the best depth agreement among the four
    var missed = 0.0; // the weight of the texels with no sample
    var near_acc = vec4<f32>(0.0); // the others, whatever their weight
    var near_w = 0.0;
    for (var k = 0; k < 4; k = k + 1) {
        let o = vec2<i32>(k & 1, k >> 1);
        let p = clamp(b + o, vec2<i32>(0), vd - 1);
        let bw = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
        let z = textureLoad(rs_volz, p, 0).r;
        if (z == 0.0 && skyu.lamps.w > 0.0) {
            missed = missed + bw; // (sky_recon.wgsl) no sample here: its (0, 0, 0, 1) is a mark, not clear air
            continue;
        }
        var dw = 0.001;
        let v4 = textureLoad(rs_vol, p, 0);
        if (dist < 0.0) {
            dw = select(0.001, 1.0, z < 0.0);
            if (skyu.cirrus.z > 2.5 && z > 120000.0 && v4.a < 0.05) {
                dw = max(dw, 0.5);
            }
        } else if (z >= 0.0) {
            dw = exp(-abs(z - dist) / (0.04 * dist + 0.5)) + 0.001;
            // past 3 km both ways (the far land, the sea toward its horizon) a
            // texel stands for the pixel whatever its depth: near the horizon the sea's
            // distance changes several-fold from one half-resolution row to the next, no
            // texel agreed, and every other row took no volume (a dashed dark line along
            // the sea horizon).
            // and only within a factor of 2 of the pixel's own depth: a downtown tower
            // 3-5 km off took the volume of the land 10+ km behind it (its haze, its clouds) and
            // its top dissolved into the sky.
            if (dist > 3000.0 && z > 3000.0 && ((z < 2.0 * dist && dist < 2.0 * z) || (skyu.cirrus.z > 2.5 && dist > 25000.0 && z > 25000.0))) {
                dw = max(dw, 0.5);
            }
        } else if (skyu.cirrus.z > 2.5 && dist > 120000.0 && v4.a < 0.05) {
            dw = max(dw, 0.5);
        }
        let w = bw * dw;
        acc = acc + v4 * w;
        wsum = wsum + w;
        near_acc = near_acc + v4 * ((bw + 0.05) * dw);
        near_w = near_w + (bw + 0.05) * dw;
        agree = max(agree, dw);
    }
    // Thin full-resolution geometry (bridge lattice, poles, tree tips, tower spires)
    // whose four half-resolution texels all hit sky or far background cannot borrow
    // sky/cloud texels (which would paint cloud puffs over foreground poles), nor can
    // it take zero fog (which pops dark crisp silhouettes through dense fog): evaluate
    // the smooth analytical aerial + marine fog fallback at its exact depth `dist`.
    if (missed > 0.0) {
        acc = near_acc;
        wsum = near_w;
    }
    // A pixel none of its four half-resolution texels stands for: a sky gap a pixel or two wide in a lattice or
    // under a cross beam, or a thing that thin in front of what the texels saw. (`thin_fog`, natural_sky.rs) takes
    // the air from the volume itself; the analytical fallback below left dark and blue specks.
    if (agree < 0.05 && skyu.lamps.w > 0.0) {
        return rs_thin_volume(b, vd, dist, ray, acc / max(wsum, 1e-6));
    }
    if (dist >= 0.0 && agree < 0.05) {
        var fog = rs_fallback_fog(dist, ray);
        // (`thin_fog`, natural_sky.rs) a thin thing far inside a fog bank: the fallback does not
        // know the bank's shape and left it dark specks; where the texels beside it hold more
        // fog than the fallback, take most of theirs
        let thin = skyu.lamps.w * smoothstep(150.0, 800.0, dist);
        if (thin > 0.0) {
            var near = fog;
            for (var k = 0; k < 4; k = k + 1) {
                let p = clamp(b + vec2<i32>(k & 1, k >> 1), vec2<i32>(0), vd - 1);
                let v = textureLoad(rs_vol, p, 0);
                if (v.a < near.a) {
                    near = v;
                }
            }
            fog = mix(fog, near, 0.75 * thin);
        }
        return fog;
    }
    return acc / max(wsum, 1e-6);
}

/// (lighting, `--lit-fog`) the lamps' and headlamps' light the fog scatters
/// toward the eye in front of a pixel at view distance `dist` (< 0: the sky,
/// the whole volume) along `ray`: the integrated froxel volume read at the
/// pixel's view depth (its texel k holds the light from the eye to slice k's
/// far face; log slices over the clusters' near .. far). Added on top of the
/// volume's result: the volume already carries this fog's extinction of the
/// scene. Zero without the feature or when the volume was not made this frame
/// (by day, no lights).
fn rs_lit_fog(uv: vec2<f32>, dist: f32, ray: vec3<f32>) -> vec3<f32> {
    if (!lk_lx_on(LX_BIT_LIT_FOG) || rs_lit_fog_state[0] != skyu.flags.y) {
        return vec3<f32>(0.0);
    }
    var s = 1.0;
    if (dist >= 0.0) {
        let vz = max(dist * dot(ray, skyu.cam_fwd.xyz), skyu.cluster.x);
        s = clamp(log(vz / skyu.cluster.x) / log(skyu.cluster.y / skyu.cluster.x), 0.0, 1.0);
    }
    // across the screen a cubic B-spline over the froxel columns (four trilinear taps, Sigg and
    // Hadwiger 2005): bilinear over 12 px columns drew a lamp's halo as a soft square.
    let dims = vec3<f32>(textureDimensions(rs_lit_fog_vol));
    let w = s - 0.5 / dims.z;
    let q = uv * dims.xy - 0.5;
    let i = floor(q);
    let f = q - i;
    let f2 = f * f;
    let f3 = f2 * f;
    let w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
    let w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    let w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
    let w3 = f3 / 6.0;
    let g0 = w0 + w1;
    let g1 = w2 + w3;
    let t0 = (i - 0.5 + w1 / g0) / dims.xy;
    let t1 = (i + 1.5 + w3 / g1) / dims.xy;
    var l = textureSampleLevel(rs_lit_fog_vol, rs_lin, vec3<f32>(t0.x, t0.y, w), 0.0).rgb * (g0.x * g0.y);
    l = l + textureSampleLevel(rs_lit_fog_vol, rs_lin, vec3<f32>(t1.x, t0.y, w), 0.0).rgb * (g1.x * g0.y);
    l = l + textureSampleLevel(rs_lit_fog_vol, rs_lin, vec3<f32>(t0.x, t1.y, w), 0.0).rgb * (g0.x * g1.y);
    l = l + textureSampleLevel(rs_lit_fog_vol, rs_lin, vec3<f32>(t1.x, t1.y, w), 0.0).rgb * (g1.x * g1.y);
    return select(max(l, vec3<f32>(0.0)), vec3<f32>(0.0), any(l != l));
}

const TWI_SOFT_OFFSETS = array<vec2<i32>, 16>(
    vec2<i32>(-2, 0), vec2<i32>(2, 0), vec2<i32>(0, -2), vec2<i32>(0, 2),
    vec2<i32>(-4, -3), vec2<i32>(4, -3), vec2<i32>(-4, 3), vec2<i32>(4, 3),
    vec2<i32>(-5, 0), vec2<i32>(5, 0), vec2<i32>(0, -5), vec2<i32>(0, 5),
    vec2<i32>(-9, -4), vec2<i32>(9, 4), vec2<i32>(-4, 9), vec2<i32>(4, -9),
);
const TWI_SOFT_WEIGHTS = array<f32, 16>(
    1.8, 1.8, 1.8, 1.8,
    1.15, 1.15, 1.15, 1.15,
    1.1, 1.1, 1.1, 1.1,
    0.55, 0.55, 0.55, 0.55,
);
/// Sky-only 3-ring isotropic Gaussian cloud softener over half-res `rs_vol` & `rs_volz`:
/// In `sky_volume.wgsl:2064-2067`, `rs_vol.a = T_cloud * (1 - w)` and `rs_volz = -1 - T_cloud * w`,
/// so `T_cloud = clamp(rs_vol.a + clamp(-rs_volz - 1.0, 0.0, 1.0), 0.0, 1.0)` is mathematically
/// exact at every sun altitude (twilight `w = 1` AND full night `w = 0`).
/// Returns `vec4(soft_vol_rgb, soft_T_cloud)` and writes Gaussian-blurred `vol.a` into `soft_a_out`,
/// nearby clear-sky radiance into `sky_out`, and continuous clear-sky weight into `sky_w_out`.
fn rs_soft_twi_cloud(
    uv: vec2<f32>,
    center: vec4<f32>,
    sky_out: ptr<function, vec3<f32>>,
    sky_w_out: ptr<function, f32>,
    soft_a_out: ptr<function, f32>,
) -> vec4<f32> {
    let vd = rs_active_dims(textureDimensions(rs_vol));
    let base = vec2<i32>(clamp(uv * vec2<f32>(vd), vec2<f32>(0.0), vec2<f32>(vd - 1)));
    let cz = textureLoad(rs_volz, base, 0).r;
    let ct = select(1.0, clamp(center.a + clamp(-cz - 1.0, 0.0, 1.0), 0.0, 1.0), cz < 0.0);
    // 3 isotropic rings (radii ~2, ~5, ~9 half-res texels) melt jagged half-res cloud
    // stair-stepping into feathery wisps while strictly skipping foreground geometry (`z >= 0.0`).
    var acc_rgb = center.rgb * 2.2;
    var acc_a = center.a * 2.2;
    var acc_t = ct * 2.2;
    var wsum = 2.2;
    let ct3 = ct * ct * ct;
    var sky_rgb = center.rgb * (ct3 * 2.2);
    var sky_w = ct3 * 2.2;
    for (var k = 0; k < 16; k = k + 1) {
        let p = clamp(base + TWI_SOFT_OFFSETS[k], vec2<i32>(0), vd - 1);
        let z = textureLoad(rs_volz, p, 0).r;
        if (z < 0.0) {
            let w = TWI_SOFT_WEIGHTS[k];
            let v4 = textureLoad(rs_vol, p, 0);
            let t = clamp(v4.a + clamp(-z - 1.0, 0.0, 1.0), 0.0, 1.0);
            acc_rgb = acc_rgb + v4.rgb * w;
            acc_a = acc_a + v4.a * w;
            acc_t = acc_t + t * w;
            wsum = wsum + w;
            let t3 = t * t * t * w;
            sky_rgb = sky_rgb + v4.rgb * t3;
            sky_w = sky_w + t3;
        }
    }
    let soft_rgb = acc_rgb / wsum;
    let soft_t = acc_t / wsum;
    *sky_out = sky_rgb / max(sky_w, 1e-5);
    *sky_w_out = sky_w / wsum;
    *soft_a_out = acc_a / wsum;
    return vec4<f32>(soft_rgb, soft_t);
}

/// Mean of exp(-h / H) along a ray. Use the same units for both heights and the scale.
fn rs_air_mean_exp(h0: f32, h1: f32, hs: f32) -> f32 {
    let a = h0 / hs;
    let b = h1 / hs;
    if (abs(b - a) < 1e-3) {
        return exp(-0.5 * (a + b));
    }
    return (exp(-a) - exp(-b)) / (b - a);
}

// sf:FAR_HAZE+
/// (`--far-haze`) the skyline aerial's day pull-back (`rs_aaa_vol`) at weight `w`, which the
/// caller gives toward the sun only. Away from the sun the pull-back left the city the haze of
/// about 100 km visibility (in-scatter over the horizon sky 0.079 at 2.25 km and 0.22 at
/// 4.37 km: in-scatter probe, look-base cbcf78c9, 12:30), against the 39 km of the medium's own
/// measured column (eo-sky frame.rs `CLEAR_DAY_AOD_550`, AERONET; Koschmieder
/// 1 - exp(-3.912 d / V)): there the medium is drawn as it is, its in-scatter, extinction and
/// colour. Toward the sun the pulled-back haze already sat at 17-34 km (the Salesforce tower
/// 0.84 km off at 17:00: 0.09-0.18 of the sky either side of it), so there it is as before.
fn rs_far_pull_back(vol_in: vec4<f32>, w: f32, sunward: f32) -> vec4<f32> {
    if (w <= 0.0) {
        return vol_in;
    }
    let cs_on = skyu.cirrus.z > 2.5;
    let low_sun = smoothstep(0.45, 0.05, skyu.atmo.y);
    let sun_warm = select(vec3<f32>(1.20, 0.96, 0.72), vec3<f32>(1.06, 0.98, 0.90), cs_on);
    let spec_tint = mix(vec3<f32>(0.78, 0.96, 1.22), mix(vec3<f32>(1.06, 0.98, 0.88), sun_warm, low_sun), sunward);
    let sun_lift = select(0.52, mix(0.46, 0.34, low_sun), cs_on);
    let lift_scale = mix(1.0, mix(0.44, sun_lift, sunward), w);
    let tr_pow = select(0.54, mix(0.54, 0.44, low_sun), cs_on);
    let trans = mix(vol_in.a, pow(clamp(vol_in.a, 0.0, 1.0), tr_pow), w);
    let ins = vol_in.rgb * mix(vec3<f32>(1.0), spec_tint, w * 0.72) * lift_scale;
    return vec4<f32>(ins, trans);
}
// sf:end

// (`--natural-twilight`) The clouds of a low sun and the blue hour, after every branch below has
// had its say (the blue hour's own feathering reads the cloud volume itself, so a grade of its
// input never reached it: flat violet shapes with cut edges stood brighter than the sky). Their
// light and cover are the volume's over some nine half-resolution texels, so the edge is soft; the
// colour a warm grey at sunset going to a dull mauve, darker than the sky after sunset; the cover
// eased, thin edges first.
fn rs_aaa_vol(volume: vec4<f32>, uv: vec2<f32>, dist: f32, ray: vec3<f32>, d: f32, sea_t: f32) -> vec4<f32> {
    return rs_no_green(rs_aaa_vol_dusk(volume, uv, dist, ray, d, sea_t));
}

// (`--true-sunset`, `more2.w`) an evening sky lit from below is orange, pink, then violet-grey:
// where the warm light and the blue grade mix, green is held under the mean of red and blue.
fn rs_no_green(c: vec4<f32>) -> vec4<f32> {
    let w = skyu.more2.w * (1.0 - smoothstep(0.05, 0.12, look.sun.y)) * smoothstep(-0.14, -0.08, look.sun.y);
    return vec4<f32>(c.r, mix(c.g, min(c.g, 0.47 * (c.r + c.b)), w), c.b, c.a);
}

fn rs_aaa_vol_dusk(volume: vec4<f32>, uv: vec2<f32>, dist: f32, ray: vec3<f32>, d: f32, sea_t: f32) -> vec4<f32> {
    let graded = rs_aaa_vol_sky(volume, uv, dist, ray, d, sea_t);
    // (`natural.w`: the switch itself; `natural.x` is none once the sun is 2 degrees down)
    if (!(skyu.natural.w > 0.0 && d <= 0.0 && sea_t >= 1e8 && look.sun.y < 0.10) || skyu.atmo3.x > 0.5) {
        return graded;
    }
    var clear_rgb = vec3<f32>(0.0);
    var clear_w = 0.0;
    var soft_a = volume.a;
    let soft = rs_soft_twi_cloud(uv, volume, &clear_rgb, &clear_w, &soft_a);
    let cover = clamp(1.0 - soft.a, 0.0, 1.0);
    // (a thin edge stays mostly sky: at full weight from a cover of 0.12 the clouds were cut out)
    let w = skyu.natural.w * (1.0 - smoothstep(0.03, 0.10, look.sun.y)) * smoothstep(0.02, 0.80, cover);
    if (!(w > 0.0)) {
        return graded;
    }
    let after = smoothstep(0.0, -0.09, look.sun.y);
    let tint = mix(vec3<f32>(1.12, 0.99, 0.86), vec3<f32>(1.02, 0.94, 1.22), after);
    // after sunset the sky round a cloud is what lights it: half its colour is the clear sky's beside it
    let own = tint * (lk_luma(soft.rgb) * mix(0.9, 0.52, after));
    let beside = rs_sky_colour(clear_rgb, ray.y) * mix(0.8, 0.62, cover);
    let light = mix(own, beside, 0.55 * after * smoothstep(0.0, 0.2, clear_w));
    let thick = mix(1.0, soft_a, 0.75);
    // the thin edge is the clear sky beside it, not the volume's own violet: that stood as a rim
    let edge = after * smoothstep(0.0, 0.06, cover) * smoothstep(0.0, 0.2, clear_w);
    let under = mix(graded, vec4<f32>(rs_sky_colour(clear_rgb, ray.y), soft_a), edge);
    return mix(under, vec4<f32>(light, thick), w);
}

fn rs_aaa_vol_sky(volume: vec4<f32>, uv: vec2<f32>, dist: f32, ray: vec3<f32>, d: f32, sea_t: f32) -> vec4<f32> {
    var vol_in = volume;
    if (!SF_AAA_AERIAL) {
        return vol_in;
    }
    // Night photographic sky & skyline veil upgrade (`06a_night_skyline`, `06b_night_street`) +
    // silky feathered blue-hour twilight clouds (`10_neighborhood_dusk_houses`, sun_alt = -7 deg):
    // cleanly separates blue-hour twilight (`sun.y ~ -0.12`) from full night (`sun.y < -0.20`).
    let deep_n = smoothstep(0.88, 1.0, skyu.night.z) * (1.0 - smoothstep(-0.24, -0.16, look.sun.y));
    let dusk_n = smoothstep(0.18, 0.72, skyu.night.z) * (1.0 - smoothstep(-0.02, 0.04, look.sun.y)) * (1.0 - deep_n);
    if ((deep_n > 0.001 || dusk_n > 0.001) && skyu.atmo3.x <= 0.5) {
        let el = clamp(ray.y, 0.0, 1.0);
        let is_sky = d <= 0.0 && sea_t >= 1e8;
        let vl = lk_luma(vol_in.rgb);
        var out_rgb = vol_in.rgb;
        var out_a = vol_in.a;
        if (deep_n > 0.001) {
            let hz_w = exp(-el / 0.11);
            let indigo_grad = mix(vec3<f32>(0.24, 0.44, 1.36), vec3<f32>(0.54, 0.56, 1.08), hz_w * 0.55);
            let target_l = select(vl * mix(0.48, 0.64, hz_w), max(vl * mix(0.56, 0.74, hz_w), select(0.0011, 0.0, TRUE_SOURCES) / max(look.key.w, 0.25)), is_sky);
            let ind_rgb = indigo_grad * (target_l / max(lk_luma(indigo_grad), 1e-4));
            let blend_n = deep_n * select(smoothstep(180.0, 1400.0, dist) * 0.80, 0.88, is_sky);
            let dark_veil = 1.0 - smoothstep(0.06, 0.22, vl * max(look.key.w, 0.25));
            out_rgb = mix(out_rgb, ind_rgb, blend_n * dark_veil);
            if (is_sky) {
                // At deep night (`sun_alt <= -16 deg`, `skyu.atmo2.y == 0`), `rs_vol.a` IS the true
                // cumulus transmittance blocking `look_sky`'s midnight dome behind it (`rs_scene` does
                // `dome * vol.a + vol.rgb`), while clear sky has `vol = (sky_city_glow, dome_share)`.
                // Because `rs_scene` is linear in `(vol.rgb, vol.a)`, taking a strict convex blend
                // between the 3-ring Gaussian-feathered cloud `(cloud_graded, soft_a_n)` and the
                // exact clear-sky state `(clear_graded, dome_share)` dissolves dark horizon cumulus
                // cutouts behind Transamerica/Embarcadero 4 into silky atmospheric wisps with ZERO
                // double-counting / bright-puff overshoot and sharp untouched clear-sky stars.
                var n_sky = vec3<f32>(0.0);
                var n_sw = 0.0;
                var soft_a_n = vol_in.a;
                let sv_n = rs_soft_twi_cloud(uv, vol_in, &n_sky, &n_sw, &soft_a_n);
                let raw_cov_n = clamp(1.0 - sv_n.a, 0.0, 1.0);
                if (raw_cov_n > 0.001) {
                    let blur_wn = smoothstep(0.001, 0.22, raw_cov_n);
                    let ind_norm = max(lk_luma(indigo_grad), 1e-4);
                    let sky_floor = 0.0011 / max(look.key.w, 0.25);
                    let grade_k = mix(0.56, 0.74, hz_w);
                    let exp_k = max(look.key.w, 0.25);
                    // Grade both the blurred cloud in-scatter and the exact clear-sky in-scatter
                    // with the identical deep-night indigo formula used on clear sky above.
                    let sv_l = lk_luma(sv_n.rgb);
                    let sv_ind = indigo_grad * (max(sv_l * grade_k, sky_floor) / ind_norm);
                    let sv_dv = 1.0 - smoothstep(0.06, 0.22, sv_l * exp_k);
                    let cloud_graded = mix(sv_n.rgb, sv_ind, deep_n * 0.88 * sv_dv);

                    let anal_raw = select(vec3<f32>(0.0), sky_city_glow(ray, skyu.eye.xyz, skyu.amb_top.w), skyu.amb_top.w > 0.0);
                    let clear_raw = mix(anal_raw, n_sky, smoothstep(0.0, 0.35, n_sw));
                    let cl_l = lk_luma(clear_raw);
                    let cl_ind = indigo_grad * (max(cl_l * grade_k, sky_floor) / ind_norm);
                    let cl_dv = 1.0 - smoothstep(0.06, 0.22, cl_l * exp_k);
                    let clear_graded = mix(clear_raw, cl_ind, deep_n * 0.88 * cl_dv);

                    // Strict convex dissolve toward clear midnight sky: ~88% near horizon so crisp
                    // dark cumulus blobs behind the skyline melt seamlessly, ~84% higher up so
                    // upper night clouds read as whisper-faint atmospheric veils without puff glow.
                    let dome_share = clamp(1.0 - skyu.atmo2.y, 0.0, 1.0);
                    let dissolve = mix(0.88, 0.84, smoothstep(0.04, 0.25, el));
                    let soft_vol_rgb = mix(cloud_graded, clear_graded, dissolve);
                    let soft_vol_a = mix(soft_a_n, dome_share, dissolve);
                    let w_n = blur_wn * deep_n * dark_veil;
                    out_rgb = mix(out_rgb, soft_vol_rgb, w_n);
                    out_a = mix(out_a, soft_vol_a, w_n);
                }
            }
// sf:NIGHT_SKY+
            // (`--night-sky`) under a clear sky the volume's night light keeps its own colour and
            // level: the regrade above (to indigo, over a floor of 0.0011 / exposure on the sky) is
            // not applied; with the deck's cover it returns, as the dome's tints do (night_sky.wgsl
            // `ns_weight`: the city's light on cloud is not the switch's)
            let ns_clear = clamp(1.0 - skyu.cloud0.z, 0.0, 1.0);
            out_rgb = mix(out_rgb, vol_in.rgb, ns_clear);
            out_a = mix(out_a, vol_in.a, ns_clear);
// sf:end
        }
        if (dusk_n > 0.001 && is_sky) {
            // Smooth & feather blue-hour twilight clouds (`10_neighborhood_dusk_houses`):
            // 3-ring isotropic Gaussian filter melts half-res stair-stepping into feathery wisps,
            // and a 100% continuous clear-sky blend (`smoothstep(0.0, 0.45, clear_w)`) softly lifts
            // dark unlit cloud undersides into the twilight sky gradient with ZERO rim halo or hard step.
            var clear_sky = vec3<f32>(0.0);
            var clear_w = 0.0;
            var soft_a_d = vol_in.a;
            let sv = rs_soft_twi_cloud(uv, vol_in, &clear_sky, &clear_w, &soft_a_d);
            let raw_cov = clamp(1.0 - sv.a, 0.0, 1.0);
            if (raw_cov > 0.001) {
                // Smoothly melt jagged cloud pixels into the 3-ring Gaussian blur (preserves sharp stars on clear sky).
                let blur_w = smoothstep(0.001, 0.22, raw_cov);
                let base_c = mix(out_rgb, sv.rgb, blur_w);
                // Continuous twilight sky anchor: matches physical twilight gradient smoothly across large clouds.
                let twi_grad = mix(vec3<f32>(0.50, 0.42, 0.56), vec3<f32>(0.18, 0.30, 0.64), smoothstep(0.04, 0.44, el));
                let sv_l = max(lk_luma(sv.rgb), select(0.0012, 0.0, TRUE_SOURCES) / max(look.key.w, 0.25));
                let fb_l = sv_l * mix(1.52, 1.38, smoothstep(0.06, 0.45, el));
                let fallback_sky = twi_grad * (fb_l / max(lk_luma(twi_grad), 1e-4));
                let sky_est = mix(fallback_sky, clear_sky, smoothstep(0.0, 0.45, clear_w));
                // Gentle atmospheric translucency: soft velvety twilight wisps ~12-22% deeper than surrounding sky.
                let veil_w = raw_cov * mix(0.56, 0.72, smoothstep(0.05, 0.44, el));
                let wisp = mix(base_c, sky_est * mix(0.95, 0.82, raw_cov), veil_w);
                out_rgb = mix(out_rgb, wisp, dusk_n);
            }
        }
        // (`--night-colors`) the air's light over the far land was 8 times the sky behind it (550
        // against 70 in the frame's units): the last hill stood lighter than the sky's foot
        if (skyu.fog2.z > 0.0) {
            let share = select(SKY_NIGHT_AIR_SHARE, 1.0, is_sky);
            out_rgb = mix(out_rgb, sky_night_glow(out_rgb) * share, deep_n);
        }
        return vec4<f32>(out_rgb, out_a);
    }
    if (d <= 0.0 || dist <= 0.0 || sea_t <= dist || skyu.atmo3.x > 0.5 || skyu.atmo2.x < 0.5) {
        return vol_in;
    }
    // (`--air-lens`) the volume's aerial perspective is the medium's own (sky_volume.wgsl
    // `vol_air_aerial`): no pull-back of the haze over the skyline.
    if (SF_AIR_LENS && SF_CINEMATIC && sky_on(skyu.flags.x, SKY_CINEMATIC)) {
        return vol_in;
    }
    // Preserve crisp atmospheric depth layering across 0.4-5 km skyline (Embarcadero -> FiDi -> hills)
    // by pulling back excessive near-range milky warm/grey veil while converging smoothly to full
    // volume haze on the horizon. Far hills use the layer depth below.
    let near_skyline = 1.0 - smoothstep(2200.0, 8200.0, dist);
    let day_a = select(smoothstep(-0.02, 0.10, skyu.atmo.y), smoothstep(-0.05, 0.012, skyu.atmo.y), skyu.cirrus.z > 2.5);
    if (day_a <= 0.001) {
        return vol_in;
    }
// sf:FAR_HAZE+
    // Beyond the skyline, a ray to a ridge leaves the shallow coastal
    // layer sooner than one to its foot. Redistribute part of the clear
    // air column into that layer. Preserve the sea-level optical depth
    // and the source radiance as the path thins (Beer-Lambert).
    if (dist > 2200.0 && skyu.cloud3.x <= 0.0 && vol_in.a > 0.0 && vol_in.a < 0.9999) {
        let h0 = max(skyu.eye.y - SKY_SEA_Y, 0.0);
        let h1 = max(skyu.eye.y + ray.y * dist - SKY_SEA_Y, 0.0);
        // The marine scale used by vol_exp_height_fog. The fraction of
        // the column in the low layer is an estimate for clear days.
        let low = rs_air_mean_exp(h0, h1, 115.0);
        let mixed = rs_air_mean_exp(h0, h1, max(RS_AIR_HAZE_H_M, skyu.atmo_o.w));
        let fraction = 0.68 * day_a * (1.0 - near_skyline) * smoothstep(0.0, 40.0, h1);
        let depth_ratio = 1.0 - fraction * max(mixed - low, 0.0);
        let tr = pow(vol_in.a, depth_ratio);
        let scatter = vol_in.rgb * ((1.0 - tr) / (1.0 - vol_in.a));
        vol_in = vec4<f32>(scatter, tr);
    }
// sf:end
    if (near_skyline <= 0.001) {
        return vol_in;
    }
    let clear_air = smoothstep(0.30, 0.55, vol_in.a);
    let w = near_skyline * day_a * clear_air;
    let cs = clamp(dot(ray, skyu.atmo.xyz), -1.0, 1.0);
    let sunward = smoothstep(0.25, 0.92, cs);
// sf:FAR_HAZE+
    // (`--far-haze`) the pull-back toward the sun only (`rs_far_pull_back`).
    return rs_far_pull_back(vol_in, w * sunward, sunward);
// sf:end
    let low_sun = smoothstep(0.45, 0.05, skyu.atmo.y);
    let spec_tint = mix(vec3<f32>(0.78, 0.96, 1.22), mix(vec3<f32>(1.06, 0.98, 0.88), vec3<f32>(1.20, 0.96, 0.72), low_sun), sunward);
    let lift_scale = mix(1.0, mix(0.44, 0.52, sunward), w);
    let trans = mix(vol_in.a, pow(clamp(vol_in.a, 0.0, 1.0), 0.54), w);
    let ins = vol_in.rgb * mix(vec3<f32>(1.0), spec_tint, w * 0.72) * lift_scale;
    return vec4<f32>(ins, trans);
}

// (`--photo-tonemap`) Clear late-afternoon low-sun envelope (`sun_alt ~ 12..26 deg`, clear sky):
// strictly 0 at blue hour, night, overcast, midday, and whenever `SF_PHOTO_TONEMAP` is off.
fn rs_photo_golden_w() -> f32 {
    if (!SF_PHOTO_TONEMAP) {
        return 0.0;
    }
    return smoothstep(0.052, 0.208, look.sun.y)
        * (1.0 - smoothstep(0.438, 0.643, look.sun.y))
        * (1.0 - smoothstep(0.25, 0.75, clamp(look.wx.x, 0.0, 1.0)));
}

// (`--photo-tonemap`) Dry daytime SF marine-layer overcast sky envelope:
// strictly 0 on clear day, golden hour, blue hour, night, rain/fog veils, and when `SF_PHOTO_TONEMAP` is off.
fn rs_photo_overcast_sky_w() -> f32 {
    if (!SF_PHOTO_TONEMAP) {
        return 0.0;
    }
    let day_w = smoothstep(0.035, 0.22, look.sun.y);
    let ov_w = smoothstep(0.55, 0.90, clamp(look.wx.x, 0.0, 1.0));
    let low_beam = 1.0 - smoothstep(0.25, 0.55, skyu.cloud1.w);
    let dry_w = 1.0 - smoothstep(0.05, 0.35, skyu.wet.x);
    return day_w * ov_w * low_beam * dry_w;
}

/// (`--overcast-measured`, `atmo_g.w` bit 4, sky.rs) a dry overcast sky stays at the luminance the
/// deck and the meter give it: no display lift of its pixels below. Measured: with the lift the
/// sky at 20 deg over the carriageway (albedo 0.10, cc0.rs `ASPHALT_ALBEDO`) was 11.2 x it,
/// against 7.2 x for the CIE standard overcast sky (CIE S 011/E:2003 type 1) over a horizontal
/// Lambertian surface of that albedo (rounds/r2/sky).
fn rs_overcast_measured() -> bool {
    return (u32(skyu.atmo_g.w + 0.5) & 4u) != 0u;
}

/// (`--spectral-air`, `atmo_g.w` bit 16, sky.rs) the clear air's aerial perspective per colour
/// channel (sky_volume.wgsl `vol_spectral_air_on`): here the colour of what the air lets through.
fn rs_spectral_air_on() -> bool {
    return (u32(skyu.atmo_g.w + 0.5) & 16u) != 0u;
}

/// (`--spectral-air`) the three-channel model's chroma correction (sky_volume.wgsl
/// `VOL_AIR_RGB_CHROMA`, eo-look `atmosphere::RGB_CHROMA`): the per-channel law's colour taken
/// that share of the way from its luminance.
const RS_AIR_RGB_CHROMA: f32 = 0.8;

/// (`--spectral-air`) the in-scatter's weight per channel with the chroma correction
/// (sky_volume.wgsl `vol_spectral_air_ins`).
fn rs_spectral_air_ins(t: vec3<f32>, tl: f32) -> vec3<f32> {
    return vec3<f32>(1.0 - tl) + (vec3<f32>(tl) - t) * RS_AIR_RGB_CHROMA;
}

/// (`--spectral-air`) the cinematic haze's height law and its low-sun gain, as the volume's
/// (sky_volume.wgsl `VOL_CINE_HAZE_DEAD_M`, `VOL_CINE_HAZE_H_M`, `VOL_CINE_GOLDEN_GAIN`; a test
/// in sky.rs holds the copies equal).
const RS_AIR_HAZE_DEAD_M: f32 = 20.0;
const RS_AIR_HAZE_H_M: f32 = 600.0;
const RS_AIR_GOLDEN_GAIN: f32 = 0.4;

/// (`--spectral-air`) the clear air's optical depth per channel over a view distance `dist` (m)
/// along `ray`: the tables' Rayleigh (`AT_RAY`) and the aerosol (`atmo3.y` at 550 nm x its
/// Angstrom law `atmo_s`) by the same height law as the volume's aerial (sky_volume.wgsl
/// `vol_aerial`: the cinematic haze's under the cinematic look, else the path density).
fn rs_spectral_air_tau(dist: f32, ray: vec3<f32>) -> vec3<f32> {
    let eye_y = skyu.eye.y;
    let dh = ray.y * dist;
    let rayl = AT_RAY * 0.001 * exp(-max(eye_y + 0.5 * dh, 0.0) / 8000.0);
    var dens = sky_path_density(dh);
    var aer = skyu.atmo3.y;
    if (SF_CINEMATIC && sky_on(skyu.flags.x, SKY_CINEMATIC)) {
        let hs = select(RS_AIR_HAZE_H_M, skyu.atmo_o.w, skyu.atmo_o.w > 0.0);
        let a = max(min(eye_y, eye_y + dh) - RS_AIR_HAZE_DEAD_M, 0.0) / hs;
        let b = max(max(eye_y, eye_y + dh) - RS_AIR_HAZE_DEAD_M, 0.0) / hs;
        dens = select((exp(-a) - exp(-b)) / max(b - a, 1e-6), exp(-0.5 * (a + b)), b - a < 1e-3);
        let alt = asin(clamp(skyu.atmo.y, -1.0, 1.0)) * 57.29578;
        aer = skyu.atmo3.y * (1.0 + RS_AIR_GOLDEN_GAIN * smoothstep(25.0, 8.0, alt) * smoothstep(-4.0, 0.0, alt));
    }
    return (rayl + aer * dens * skyu.atmo_s.rgb) * dist;
}

/// (`--spectral-air`) the clear air's transmittance colour, T(lambda) / T_lum, for a pixel whose
/// volume let `va` through: the air's own path when the volume holds no more than it (a cloud or
/// a fog bank in front takes no colour), and as much of it as the volume kept where the skyline's
/// haze was pulled back toward the sun (`rs_aaa_vol`).
fn rs_spectral_air_chroma(dist: f32, ray: vec3<f32>, va: f32) -> vec3<f32> {
    let tau = rs_spectral_air_tau(dist, ray);
    let lum = vec3<f32>(0.2126, 0.7152, 0.0722);
    let tl0 = dot(exp(-tau), lum);
    var k = 1.0;
    if (tl0 < 0.9999) {
        k = clamp(log(clamp(va, 1e-6, 1.0)) / log(tl0), 0.0, 1.0);
    }
    let t = exp(-tau * k);
    let tlk = max(dot(t, lum), 1e-6);
    // the chroma correction about the luminance (`RS_AIR_RGB_CHROMA`)
    return (vec3<f32>(tlk) + (t - vec3<f32>(tlk)) * RS_AIR_RGB_CHROMA) / tlk;
}

// (`--photo-tonemap`) Clean pale-blue far skyline horizon aerial scatter with a subtle warm
// sunward horizon touch (`dist > 320 m`), leaving foreground park turf, trees, and non-golden
// scenes 100% untouched.
fn rs_photo_golden_vol(vol_in: vec4<f32>, dist: f32, ray: vec3<f32>, d: f32, sea_t: f32) -> vec4<f32> {
    if (!SF_PHOTO_TONEMAP || d <= 0.0 || dist <= 320.0 || sea_t <= dist || skyu.atmo3.x > 0.5 || skyu.atmo2.x < 0.5) {
        return vol_in;
    }
    let gw = rs_photo_golden_w();
    if (gw <= 0.001) {
        return vol_in;
    }
    let far_skyline = smoothstep(320.0, 2200.0, dist);
    let hz = exp(-clamp(ray.y, 0.0, 1.0) / 0.14);
    let warm = mix(vec3<f32>(1.0), vec3<f32>(1.015, 1.000, 0.972), gw * far_skyline * hz * 0.65);
    return vec4<f32>(vol_in.rgb * warm, vol_in.a);
}

// (`--photo-tonemap`) Photographic daytime sky dome polish (sky pixels only):
// - Dry daytime SF marine-layer overcast: lifts dim flat grey overcast sky toward luminous
//   white-grey (`Y ~ 228-244`, unclipped `p99 <= 246`) so overhanging tree canopies pop cleanly;
// - Clear late-afternoon / golden hour: preserves crisp natural pale-blue upper sky and clean
//   neutral white clouds (no sepia/yellow cloud cast) with only a delicate low sunward horizon glow.
fn rs_photo_sky(rgb: vec3<f32>, ray: vec3<f32>) -> vec3<f32> {
    if (!SF_PHOTO_TONEMAP || skyu.atmo3.x > 0.5 || skyu.atmo2.x < 0.5) {
        return rgb;
    }
    var c = rgb;
    let ov_sky = rs_photo_overcast_sky_w();
    if (ov_sky > 0.001 && !rs_overcast_measured()) {
        let cl = lk_luma(c);
        let elev = smoothstep(0.02, 0.45, clamp(ray.y, 0.0, 1.0));
        let crisp_wg = mix(c, vec3<f32>(cl) * vec3<f32>(0.996, 1.000, 1.010), 0.36 * ov_sky);
        let lum_lift = mix(1.0, mix(1.38, 1.58, elev), ov_sky);
        c = crisp_wg * lum_lift;
    }
    let gw = rs_photo_golden_w();
    if (gw > 0.001) {
        let cs_on = skyu.cirrus.z > 2.5;
        let cl = max(lk_luma(c), 1e-4);
        let blue_ex = (c.b - 0.5 * (c.r + c.g)) / cl;
        let sky_b = smoothstep(0.02, 0.14, blue_ex);
        let hz = exp(-clamp(ray.y, 0.0, 1.0) / 0.14);
        let c_sun = clamp(dot(ray, look.sun.xyz), -1.0, 1.0);
        let sunward = smoothstep(0.10, 0.90, c_sun);
        let crisp_blue = mix(vec3<f32>(1.0), vec3<f32>(0.958, 0.996, 1.052), sky_b * (1.0 - 0.65 * hz));
        let hz_w = select(
            hz * (0.25 + 0.75 * sunward),
            exp(-clamp(ray.y, 0.0, 1.0) / 0.065) * smoothstep(0.84, 0.97, c_sun),
            cs_on,
        );
        let hz_warm = mix(vec3<f32>(1.0), vec3<f32>(1.020, 1.002, 0.972), hz_w);
        c = c * mix(vec3<f32>(1.0), crisp_blue * hz_warm, gw);
    }
    return c;
}

fn rs_scene(p: vec2<i32>, dims: vec2<i32>, vol: vec4<f32>) -> vec3<f32> {
    let c = textureLoad(rs_hdr, clamp(p, vec2<i32>(0), dims - 1), 0).rgb;
    let out = max(c, vec3<f32>(0.0)) * vol.a + vol.rgb;
    // the sky (no depth): here, so the pixel and the neighbours that clip its history agree
    if (textureLoad(rs_depth, clamp(p, vec2<i32>(0), dims - 1), 0) <= 0.0) {
        let uv = (vec2<f32>(p) + vec2<f32>(0.5)) / vec2<f32>(dims);
        let far = look.inv_view_proj * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0);
        return rs_sky_colour(out, normalize(far.xyz / far.w).y);
    }
    return out;
}

// sf:AIR_LENS+
/// (`--air-lens`) the city's aerosol layer (sky_volume.wgsl `VOL_AIR_URBAN_EXT_KM`, `_H_KM`).
const RS_AIR_URBAN_EXT_KM: f32 = 0.08;
const RS_AIR_URBAN_H_KM: f32 = 0.5;

/// (`--air-lens`) the clear air's transmittance colour over a view distance `dist` (m) along
/// `ray`, against its luminance: the tables' Rayleigh and aerosol (`atmo_r`, `atmo_m`, `atmo_s`,
/// each thinning with its own scale height along the path). The volume carries one
/// transmittance (its luminance); this is its colour, so a far sunlit face loses its blue to the
/// air (warmer) while the air's in-scatter lifts it toward the sky's blue.
fn rs_air_chroma(dist: f32, ray: vec3<f32>) -> vec3<f32> {
    let h0 = max(skyu.eye.y, 0.0) * 0.001;
    let h1 = max(skyu.eye.y + ray.y * dist, 0.0) * 0.001;
    let dr = rs_air_mean_exp(h0, h1, max(skyu.atmo_r.w, 0.5));
    let dm = rs_air_mean_exp(h0, h1, max(skyu.atmo_m.z, 0.05));
    let du = rs_air_mean_exp(h0, h1, RS_AIR_URBAN_H_KM);
    let tau = (skyu.atmo_r.rgb * dr + ((skyu.atmo_m.x + skyu.atmo_m.y) * dm + RS_AIR_URBAN_EXT_KM * du) * skyu.atmo_s.rgb) * (dist * 0.001);
    let t = exp(-min(tau, vec3<f32>(40.0)));
    let tl = dot(t, vec3<f32>(0.2126, 0.7152, 0.0722));
    return clamp(t / max(tl, 1e-6), vec3<f32>(0.6), vec3<f32>(1.4));
}
// sf:end

/// 5-tap Catmull-Rom history sample (Jimenez 2016).
fn rs_history(uv: vec2<f32>) -> vec3<f32> {
    let size = vec2<f32>(textureDimensions(rs_hist));
    let pos = uv * size;
    let c = floor(pos - 0.5) + 0.5;
    let f = pos - c;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let o12 = w2 / w12;
    let t0 = (c - 1.0) / size;
    let t3 = (c + 2.0) / size;
    let t12 = (c + o12) / size;
    var r = vec3<f32>(0.0);
    r = r + textureSampleLevel(rs_hist, rs_lin, vec2<f32>(t12.x, t0.y), 0.0).rgb * (w12.x * w0.y);
    r = r + textureSampleLevel(rs_hist, rs_lin, vec2<f32>(t0.x, t12.y), 0.0).rgb * (w0.x * w12.y);
    r = r + textureSampleLevel(rs_hist, rs_lin, vec2<f32>(t12.x, t12.y), 0.0).rgb * (w12.x * w12.y);
    r = r + textureSampleLevel(rs_hist, rs_lin, vec2<f32>(t3.x, t12.y), 0.0).rgb * (w3.x * w12.y);
    r = r + textureSampleLevel(rs_hist, rs_lin, vec2<f32>(t12.x, t3.y), 0.0).rgb * (w12.x * w3.y);
    let wsum = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max(r / wsum, vec3<f32>(0.0));
}

/// (`--spectral-sky`, `atmo_g.w` bit 32) Full-resolution physical sky optics: exposure-calibrated
/// radiant solar disc & halo (unlocking optical glare/light-wrap at character eye level) and
/// full-resolution astronomical Moon (visible across day, golden hour, Belt of Venus, blue hour & night).
fn rs_spectral_sky_on() -> bool {
    return (u32(max(skyu.atmo_g.w, 0.0) + 0.5) & 32u) != 0u;
}

fn rs_moon_hash(p: vec3<i32>) -> f32 {
    let q = u32(p.x) * 374761393u + u32(p.y) * 668265263u + u32(p.z) * 2147483647u;
    let h = (q ^ (q >> 13u)) * 1274126177u;
    return f32(h ^ (h >> 16u)) * (1.0 / 4294967296.0);
}

fn rs_moon_vnoise3(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let n000 = rs_moon_hash(i + vec3<i32>(0, 0, 0));
    let n100 = rs_moon_hash(i + vec3<i32>(1, 0, 0));
    let n010 = rs_moon_hash(i + vec3<i32>(0, 1, 0));
    let n110 = rs_moon_hash(i + vec3<i32>(1, 1, 0));
    let n001 = rs_moon_hash(i + vec3<i32>(0, 0, 1));
    let n101 = rs_moon_hash(i + vec3<i32>(1, 0, 1));
    let n011 = rs_moon_hash(i + vec3<i32>(0, 1, 1));
    let n111 = rs_moon_hash(i + vec3<i32>(1, 1, 1));
    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

/// Exact bilinear cloud transmittance `T_cloud = clamp(vol.a + tdisc, 0, 1)` over sky pixels,
/// invariant across day (`atmo2.y == 1`) and deep night (`atmo2.y == 0`).
fn rs_sky_cloud_t(uv: vec2<f32>) -> f32 {
    let vd = rs_active_dims(textureDimensions(rs_volz));
    let hv = uv * vec2<f32>(vd) - 0.5;
    let bi = vec2<i32>(floor(hv));
    let bf = fract(hv);
    var ct_acc = 0.0;
    var ct_w = 0.0;
    for (var k = 0; k < 4; k = k + 1) {
        let o = vec2<i32>(k & 1, k >> 1);
        let qp = clamp(bi + o, vec2<i32>(0), vd - 1);
        let zv = textureLoad(rs_volz, qp, 0).r;
        if (zv < 0.0) {
            let va = textureLoad(rs_vol, qp, 0).a;
            let tc = clamp(va + clamp(-zv - 1.0, 0.0, 1.0), 0.0, 1.0);
            let bw = select(1.0 - bf.x, bf.x, o.x == 1) * select(1.0 - bf.y, bf.y, o.y == 1);
            ct_acc = ct_acc + tc * bw;
            ct_w = ct_w + bw;
        }
    }
    return select(1.0, ct_acc / ct_w, ct_w > 1e-4);
}

/// (`--spectral-sky`) Full-resolution physical Moon disc + volcanic maria + Lommel-Seeliger phase +
/// earthshine + 12-band atmospheric reddening + twilight/night diffraction corona & 22 deg ice halo.
/// Rendered in `resolve_fs` behind `T_cloud` so the Moon appears authentically across daylight,
/// golden hour, Belt of Venus twilight, blue hour, and deep night (never erased by `atmo2.y == 1`).
fn rs_spectral_moon(ray: vec3<f32>, uv: vec2<f32>, sky_bg: vec3<f32>) -> vec3<f32> {
    let m_raw = normalize(skyu.moon.xyz);
    // Bennett atmospheric refraction on the Moon's apparent elevation (matches solar disc).
    let el_t = asin(clamp(m_raw.y, -1.0, 1.0)) * 57.29578;
    let refr = 1.0 / tan((max(el_t, -1.5) + 7.31 / (max(el_t, -1.5) + 4.4)) * 0.0174533) / 60.0;
    let el_m = (el_t + refr) * 0.0174533;
    let mh_len = max(length(m_raw.xz), 1e-6);
    let m = vec3<f32>(m_raw.x / mh_len * cos(el_m), sin(el_m), m_raw.z / mh_len * cos(el_m));
    let cos_m = clamp(dot(ray, m), -1.0, 1.0);
    let ang_rad = acos(cos_m);
    let ang_deg = ang_rad * 57.29578;
    if (ang_deg > 28.5 || el_m < -0.012) {
        return vec3<f32>(0.0);
    }
    let cloud_t = rs_sky_cloud_t(uv);
    let hor_vis = smoothstep(-0.008, 0.018, ray.y) * smoothstep(-0.010, 0.014, el_m);
    if (hor_vis <= 0.001) {
        return vec3<f32>(0.0);
    }
    // 12-band atmospheric transmittance along the Moon's sightline (natural honey-gold harvest tint near horizon).
    let tr_m = at_sun(rs_trans, rs_lin, skyu.eye.y, max(sin(el_m), 0.004));
    let tr_l = max(lk_luma(tr_m), 1e-4);
    let tr_tint = mix(vec3<f32>(1.0), clamp(tr_m / tr_l, vec3<f32>(0.35), vec3<f32>(1.65)), 0.78);
    let tr_att = clamp(tr_l, 0.14, 1.0);
    let inv_exp = 1.0 / max(look.key.w, 0.04);
    let phase_scale = clamp(skyu.moon.w / 4.2, 0.25, 1.25);
    let twi_night_w = 1.0 - smoothstep(-0.035, 0.095, look.sun.y);
    let deep_night_w = smoothstep(0.32, 0.85, skyu.night.z) * (1.0 - smoothstep(-0.14, -0.045, look.sun.y));
    let sky_l = max(lk_luma(sky_bg), 1e-5);

    var out = vec3<f32>(0.0);
    // (A) Crisp full-resolution lunar disc (0.5181 deg angular diameter; subtle perceptual boost to 0.56 deg
    //     so maria & phase terminator stay unmistakably legible at wide-angle 50-56 deg FOV).
    let rad = 0.28 * 0.0174533;
    let px_aa = 0.018 * 0.0174533;
    if (ang_rad < rad + px_aa) {
        let right = normalize(cross(m, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-5, 0.0, 0.0));
        let up = cross(right, m);
        let x = dot(ray - m * cos_m, right) / sin(rad);
        let y = dot(ray - m * cos_m, up) / sin(rad);
        let r2 = x * x + y * y;
        if (r2 < 1.05) {
            let z = sqrt(max(1.0 - min(r2, 1.0), 0.0));
            let n = right * x + up * y - m * z;
            let nl = dot(n, normalize(look.sun.xyz));
            let lit = smoothstep(-0.04, 0.09, nl);
            // Powdery Lommel-Seeliger regolith reflectance (flat bright disc, crisp limb).
            let regolith = mix(0.76, 1.0, sqrt(max(z, 0.0))) * (0.72 + 0.28 * clamp(nl, 0.0, 1.0));
            // Sculpted volcanic maria basins (Imbrium, Procellarum, Serenitatis, Tranquillitatis, Crisium, Nubium)
            // + multi-octave cratered highland detail & Tycho ray crater.
            let s_pt = vec3<f32>(x, y, z);
            var mare_mask = 0.0;
            mare_mask = max(mare_mask, 1.0 - smoothstep(0.18, 0.38, length(vec2<f32>(x + 0.22, y - 0.30))));
            mare_mask = max(mare_mask, (1.0 - smoothstep(0.20, 0.44, length(vec2<f32>((x + 0.44) * 0.85, (y - 0.02) * 0.62)))) * 0.88);
            mare_mask = max(mare_mask, (1.0 - smoothstep(0.12, 0.26, length(vec2<f32>(x - 0.16, y - 0.26)))) * 0.85);
            mare_mask = max(mare_mask, (1.0 - smoothstep(0.14, 0.30, length(vec2<f32>(x - 0.34, y - 0.04)))) * 0.90);
            mare_mask = max(mare_mask, (1.0 - smoothstep(0.08, 0.17, length(vec2<f32>(x - 0.64, y - 0.16)))) * 0.82);
            mare_mask = max(mare_mask, (1.0 - smoothstep(0.14, 0.28, length(vec2<f32>(x + 0.18, y + 0.34)))) * 0.70);
            let crater_n = rs_moon_vnoise3(s_pt * 5.2 + vec3<f32>(1.4, 2.7, 0.9)) * 0.65
                + rs_moon_vnoise3(s_pt * 11.5 + vec3<f32>(6.1, 0.4, 3.8)) * 0.35;
            let tycho = (1.0 - smoothstep(0.04, 0.16, length(vec2<f32>(x + 0.10, y + 0.56)))) * 0.16;
            let albedo = clamp(mix(0.98, 0.54, mare_mask * (0.72 + 0.42 * crater_n)) + (crater_n - 0.5) * 0.15 + tycho, 0.44, 1.14);
            let mare_col = mix(vec3<f32>(0.99, 0.97, 0.93), vec3<f32>(0.74, 0.79, 0.88), mare_mask * 0.58) * tr_tint;
            // Additive physical visibility across day (chalky white over blue sky), twilight/Belt of Venus
            // (luminous pearl-ivory), and night (crisp craters without white-blob bloom blowout).
            let day_rad = max(sky_l * 0.72, 0.28 * inv_exp) * tr_att;
            let twi_rad = max(sky_l * 2.8, 1.15 * inv_exp) * tr_att;
            let night_rad = 1.85 * phase_scale * inv_exp * tr_att;
            let disc_lvl = mix(mix(day_rad, twi_rad, twi_night_w), night_rad, deep_night_w);
            let disc_rad = mare_col * (albedo * regolith * disc_lvl);
            let earthshine = vec3<f32>(0.42, 0.54, 0.80) * (0.022 * (1.0 - skyu.stars.z) * inv_exp * twi_night_w * tr_att);
            let edge = 1.0 - smoothstep(rad - px_aa, rad + px_aa, ang_rad);
            out = out + mix(earthshine, disc_rad, lit) * (edge * cloud_t);
        }
    }

    // (B) Atmospheric lunar diffraction corona (twilight & night) + 22 deg hexagonal ice-crystal halo (night cirrus).
    let corona_gate = clamp(twi_night_w * 0.42 + deep_night_w * 0.78, 0.0, 1.0) * smoothstep(0.18, 0.82, skyu.stars.z);
    if (corona_gate > 0.005) {
        var moon_t = cloud_t;
        let mclip = skyu.vp * vec4<f32>(skyu.eye.xyz + m * 1e5, 1.0);
        if (mclip.w > 1e-3) {
            let muv = vec2<f32>(mclip.x / mclip.w * 0.5 + 0.5, 0.5 - mclip.y / mclip.w * 0.5);
            if (all(muv >= vec2<f32>(0.0)) && all(muv <= vec2<f32>(1.0))) {
                moon_t = rs_sky_cloud_t(muv);
            }
        }
        let rim_deg = max(ang_deg - 0.28, 0.0);
        let near_m = 1.0 - smoothstep(0.4, 5.5, ang_deg);
        let corona_vis = mix(cloud_t * 0.55, max(moon_t, cloud_t * 0.45), near_m);
        let c_inner = exp(-rim_deg / 0.68) * 0.24;
        let c_mid = exp(-rim_deg / 2.75) * 0.052;
        let c_broad = exp(-rim_deg / 8.8) * 0.013 * (1.0 - smoothstep(9.0, 21.0, ang_deg));
        let c_tint = mix(vec3<f32>(0.96, 0.97, 1.02) * tr_tint, vec3<f32>(0.66, 0.82, 1.08), smoothstep(0.35, 4.5, ang_deg));
        var halo = c_tint * ((c_inner + c_mid + c_broad) * corona_vis);

        let ice_veil = smoothstep(0.015, 0.16, skyu.cirrus.y + skyu.cloud1.z) * deep_night_w;
        if (ice_veil > 0.001 && ang_deg > 20.6 && ang_deg < 28.2) {
            let outer_cut = 1.0 - smoothstep(24.8, 28.0, ang_deg);
            let hr = smoothstep(21.10, 21.90, ang_deg) * exp(-max(ang_deg - 21.75, 0.0) / 1.45) * outer_cut;
            let hg = smoothstep(21.40, 22.20, ang_deg) * exp(-max(ang_deg - 22.05, 0.0) / 1.55) * outer_cut;
            let hb = smoothstep(21.75, 22.55, ang_deg) * exp(-max(ang_deg - 22.40, 0.0) / 1.65) * outer_cut;
            let prism_raw = vec3<f32>(hr, hg, hb);
            let prism_l = lk_luma(prism_raw);
            let halo_col = mix(vec3<f32>(prism_l) * vec3<f32>(0.84, 0.90, 1.02), prism_raw, 0.30);
            let m_r = normalize(cross(m, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-5, 0.0, 0.0));
            let m_u = cross(m_r, m);
            let perp = ray - m * cos_m;
            let az = atan2(dot(perp, m_u), dot(perp, m_r));
            let veil_mod = 0.68 + 0.20 * sin(az * 2.0 + 0.7) + 0.12 * cos(az * 3.0 - 1.2) + 0.08 * sin(az * 5.0 + 2.1);
            let horiz = abs(sin(az));
            let da_dog = (ang_deg - 22.2) / 1.15;
            let moon_dog = (1.0 - smoothstep(0.06, 0.28, horiz)) * exp(-da_dog * da_dog) * 0.34;
            let halo_vis = smoothstep(0.08, 0.68, cloud_t) * smoothstep(0.10, 0.65, moon_t);
            halo = halo + halo_col * ((veil_mod + moon_dog) * ice_veil * halo_vis * 0.017);
        }
        out = out + halo * (corona_gate * phase_scale * tr_att * inv_exp);
    }
    return out * hor_vis;
}

/// (`--cloud-sculpt`) Physical night lunar diffraction corona + whisper-subtle 22 deg hexagonal
/// ice-crystal lunar halo (`11-night-stars-moon`, `11_night_moon_halo.jpg`), modulated by exact
/// sky-altitude-invariant bilinear cloud transmittance `T_cloud = clamp(vol.a + tdisc, 0, 1)`.
fn rs_lunar_optics_cs(ray: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let m = normalize(skyu.moon.xyz);
    let cos_m = clamp(dot(ray, m), -1.0, 1.0);
    let ang_deg = acos(cos_m) * 57.29578;
    if (ang_deg > 28.5) {
        return vec3<f32>(0.0);
    }
    let inv_exp = 1.0 / max(look.key.w, 0.25);
    let night_w = smoothstep(0.35, 0.88, skyu.night.z) * (1.0 - smoothstep(-0.14, -0.05, look.sun.y));
    let phase_w = clamp(skyu.moon.w / 4.2, 0.0, 1.15) * smoothstep(0.22, 0.85, skyu.stars.z);
    let elev_w = smoothstep(0.01, 0.10, ray.y) * smoothstep(0.02, 0.14, skyu.moon.y);
    let base_w = night_w * phase_w * elev_w * inv_exp;
    if (base_w <= 1e-6) {
        return vec3<f32>(0.0);
    }
    let vd = rs_active_dims(textureDimensions(rs_volz));
    let hv = uv * vec2<f32>(vd) - 0.5;
    let bi = vec2<i32>(floor(hv));
    let bf = fract(hv);
    var ct_acc = 0.0;
    var ct_w = 0.0;
    for (var k = 0; k < 4; k = k + 1) {
        let o = vec2<i32>(k & 1, k >> 1);
        let qp = clamp(bi + o, vec2<i32>(0), vd - 1);
        let zv = textureLoad(rs_volz, qp, 0).r;
        if (zv < 0.0) {
            let va = textureLoad(rs_vol, qp, 0).a;
            let tc = clamp(va + clamp(-zv - 1.0, 0.0, 1.0), 0.0, 1.0);
            let bw = select(1.0 - bf.x, bf.x, o.x == 1) * select(1.0 - bf.y, bf.y, o.y == 1);
            ct_acc = ct_acc + tc * bw;
            ct_w = ct_w + bw;
        }
    }
    let cloud_t = select(1.0, ct_acc / ct_w, ct_w > 1e-4);
    var moon_t = cloud_t;
    let mclip = skyu.vp * vec4<f32>(skyu.eye.xyz + m * 1e5, 1.0);
    if (mclip.w > 1e-3) {
        let muv = vec2<f32>(mclip.x / mclip.w * 0.5 + 0.5, 0.5 - mclip.y / mclip.w * 0.5);
        if (all(muv >= vec2<f32>(0.0)) && all(muv <= vec2<f32>(1.0))) {
            let mq = clamp(vec2<i32>(muv * vec2<f32>(vd)), vec2<i32>(0), vd - 1);
            let mzv = textureLoad(rs_volz, mq, 0).r;
            if (mzv < 0.0) {
                let mva = textureLoad(rs_vol, mq, 0).a;
                moon_t = clamp(mva + clamp(-mzv - 1.0, 0.0, 1.0), 0.0, 1.0);
            }
        }
    }
    // Close silky sapphire-silver diffraction corona around lunar limb (zero bloom blowout).
    let rim_deg = max(ang_deg - 0.26, 0.0);
    let near_m = 1.0 - smoothstep(0.4, 5.5, ang_deg);
    let corona_vis = mix(cloud_t * 0.55, max(moon_t, cloud_t * 0.45), near_m);
    let c_inner = exp(-rim_deg / 0.65) * 0.22;
    let c_mid = exp(-rim_deg / 2.60) * 0.048;
    let c_broad = exp(-rim_deg / 8.5) * 0.012 * (1.0 - smoothstep(9.0, 21.0, ang_deg));
    let c_tint = mix(vec3<f32>(0.95, 0.97, 1.03), vec3<f32>(0.64, 0.80, 1.08), smoothstep(0.35, 4.5, ang_deg));
    var res = c_tint * ((c_inner + c_mid + c_broad) * corona_vis);

    // Whisper-subtle 22 deg hexagonal ice-crystal lunar halo modulated by cirrus/cloud veil.
    let ice_veil = smoothstep(0.015, 0.16, skyu.cirrus.y + skyu.cloud1.z);
    if (ice_veil > 0.001 && ang_deg > 20.6 && ang_deg < 28.2) {
        let outer_cut = 1.0 - smoothstep(24.8, 28.0, ang_deg);
        let hr = smoothstep(21.10, 21.90, ang_deg) * exp(-max(ang_deg - 21.75, 0.0) / 1.45) * outer_cut;
        let hg = smoothstep(21.40, 22.20, ang_deg) * exp(-max(ang_deg - 22.05, 0.0) / 1.55) * outer_cut;
        let hb = smoothstep(21.75, 22.55, ang_deg) * exp(-max(ang_deg - 22.40, 0.0) / 1.65) * outer_cut;
        let prism_raw = vec3<f32>(hr, hg, hb);
        let prism_l = lk_luma(prism_raw);
        let halo_col = mix(vec3<f32>(prism_l) * vec3<f32>(0.84, 0.90, 1.02), prism_raw, 0.30);
        let m_r = normalize(cross(m, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-5, 0.0, 0.0));
        let m_u = cross(m_r, m);
        let perp = ray - m * cos_m;
        let az = atan2(dot(perp, m_u), dot(perp, m_r));
        let veil_mod = 0.68 + 0.20 * sin(az * 2.0 + 0.7) + 0.12 * cos(az * 3.0 - 1.2) + 0.08 * sin(az * 5.0 + 2.1);
        let horiz = abs(sin(az));
        let da_dog = (ang_deg - 22.2) / 1.15;
        let moon_dog = (1.0 - smoothstep(0.06, 0.28, horiz)) * exp(-da_dog * da_dog) * 0.34;
        let halo_vis = smoothstep(0.08, 0.68, cloud_t) * smoothstep(0.10, 0.65, moon_t);
        res = res + halo_col * ((veil_mod + moon_dog) * ice_veil * halo_vis * 0.024);
    }
    return res * base_w;
}

/// (`--cloud-sculpt`) Ultra-subtle low-altitude convective daytime heat shimmer strictly over hot
/// sunlit distant ground/asphalt (`dist 35..950 m`, `world_y < 42 m`, dry clear strong-sun midday,
/// ground camera). Uses sub-pixel bilinear refraction with strict 4-corner same-side depth gating
/// so buildings, rooflines, sky, foreground, and Bay water stay 100% razor-crisp with zero haloing.
fn rs_heat_shimmer_cs(
    p: vec2<i32>,
    dims: vec2<i32>,
    uv: vec2<f32>,
    d: f32,
    dist: f32,
    ray: vec3<f32>,
    rel: vec3<f32>,
    sea_t: f32,
    vol_a: f32,
) -> vec3<f32> {
    if (skyu.cirrus.z <= 2.5 || d <= 0.0 || sea_t <= dist || dist <= 35.0 || dist >= 950.0) {
        return vec3<f32>(0.0);
    }
    if (look.sun.y <= 0.42 || skyu.wet.x >= 0.05 || skyu.wet.z > 0.0 || skyu.night.z >= 0.05
        || skyu.cloud3.x >= 0.0002 || look.wx.x >= 0.35 || skyu.cloud1.w <= 0.55
        || skyu.eye.y >= 25.0 || abs(ray.y) >= 0.16) {
        return vec3<f32>(0.0);
    }
    let wpos = skyu.eye.xyz + rel;
    let alt_m = max(wpos.y, 0.0);
    if (alt_m >= 42.0) {
        return vec3<f32>(0.0);
    }
    let dist_w = smoothstep(35.0, 110.0, dist) * (1.0 - smoothstep(680.0, 950.0, dist));
    let alt_w = 1.0 - smoothstep(4.0, 38.0, alt_m);
    let graze_w = 1.0 - smoothstep(0.03, 0.16, abs(ray.y));
    let sun_w = smoothstep(0.42, 0.76, look.sun.y)
        * (1.0 - smoothstep(0.08, 0.32, look.wx.x))
        * smoothstep(0.55, 0.85, skyu.cloud1.w);
    let edge_w = smoothstep(0.02, 0.06, uv.x) * (1.0 - smoothstep(0.94, 0.98, uv.x))
        * smoothstep(0.02, 0.06, uv.y) * (1.0 - smoothstep(0.94, 0.98, uv.y));
    let shimmer_w = dist_w * alt_w * graze_w * sun_w * edge_w;
    if (shimmer_w <= 0.005) {
        return vec3<f32>(0.0);
    }
    let amp_px = clamp(0.00024 / max(skyu.cluster.z * skyu.res.w, 1e-5), 0.35, 1.25) * shimmer_w;
    let t_heat = skyu.eye.w;
    let p1 = dot(wpos.xz, vec2<f32>(0.23, 0.17)) + wpos.y * 0.85 - t_heat * 2.2;
    let p2 = dot(wpos.xz, vec2<f32>(-0.19, 0.31)) + wpos.y * 1.45 - t_heat * 3.1;
    let p3 = uv.x * 72.0 + uv.y * 165.0 + t_heat * 2.6;
    let p4 = -uv.x * 54.0 + uv.y * 215.0 + t_heat * 3.4;
    let dx_w = 0.48 * sin(p1) * cos(p2 * 0.7) + 0.34 * sin(p3) + 0.18 * cos(p4);
    let dy_w = 0.52 * cos(p1 * 1.1 + 0.7) * sin(p2 * 0.8) + 0.30 * cos(p3 * 1.2) + 0.18 * sin(p4 * 0.9);
    let off_px = vec2<f32>(dx_w * 0.70, dy_w * 1.10) * amp_px;
    let h_sh = vec2<f32>(p) + off_px;
    let b0 = vec2<i32>(floor(h_sh));
    let bf = fract(h_sh);
    var sh_hdr = vec3<f32>(0.0);
    for (var k = 0; k < 4; k = k + 1) {
        let o = vec2<i32>(k & 1, k >> 1);
        let q = clamp(b0 + o, vec2<i32>(0), dims - 1);
        let dq = textureLoad(rs_depth, q, 0);
        if (dq <= 0.0 || abs(dq - d) / max(max(dq, d), 1e-5) >= 0.055) {
            return vec3<f32>(0.0);
        }
        let bw = select(1.0 - bf.x, bf.x, o.x == 1) * select(1.0 - bf.y, bf.y, o.y == 1);
        sh_hdr = sh_hdr + max(textureLoad(rs_hdr, q, 0).rgb, vec3<f32>(0.0)) * bw;
    }
    let base_hdr = max(textureLoad(rs_hdr, p, 0).rgb, vec3<f32>(0.0));
    return (sh_hdr - base_hdr) * vol_a;
}

// The drawn sky's low-sun colour (sky_common.wgsl `sky_twilight_colour`). `up`: the ray's rise.
// Not the night's: `c` holds clouds, glows and stars too (`sky_night_clear`).
fn rs_sky_colour(c: vec3<f32>, up: f32) -> vec3<f32> {
    let night = skyu.fog2.z * sky_dark_weight(skyu.atmo.y);
    let graded = sky_twilight_colour(c, up, skyu.natural.w * (1.0 - night), skyu.atmo.y, 0.0, 0.0);
    return rs_twilight_chroma(graded, max(skyu.more2.w, skyu.fog2.z));
}

// (`--true-sunset`, `--night-colors`) a twilight sky as photographed over the Bay (linear): the
// horizon's orange keeps saturation to about 0.65, the zenith's navy its 0.8 to 0.95, and between
// them it passes through a grey mauve, never a clear cyan. From the sun 1 deg up to the night.
fn rs_twilight_chroma(c: vec3<f32>, strength: f32) -> vec3<f32> {
    let w = strength * (1.0 - smoothstep(0.0, 0.05, skyu.atmo.y)) * smoothstep(-0.21, -0.14, skyu.atmo.y);
    let hi = max(c.r, max(c.g, c.b));
    let lo = min(c.r, min(c.g, c.b));
    let sat = (hi - lo) / max(hi, 1e-9);
    if (!(w > 0.0) || !(sat > 0.35)) {
        return c;
    }
    // how cyan: green standing near blue, well over red
    let cyan = smoothstep(0.4, 0.8, (c.g - c.r) / max(c.b - c.r, 1e-9)) * step(c.r, c.b);
    let cool = mix(0.95, 0.5, cyan);
    let room = mix(cool, 0.65, smoothstep(-0.05, 0.05, (c.r - c.b) / max(hi, 1e-9))) - 0.35;
    let to = 0.35 + room * (1.0 - exp(-(sat - 0.35) / room));
    let y = lk_luma(c);
    let k = to * y / max((hi - lo) - to * (hi - y), 1e-9);
    return mix(c, vec3<f32>(y) + (c - vec3<f32>(y)) * clamp(k, 0.0, 1.0), w);
}

/// The resolved pixel and (`SF_CAMERA`) its distance for the camera's depth of field.
fn rs_out(c: vec3<f32>, dist: f32) -> vec4<f32> {
    if (SF_CAMERA) {
        return vec4<f32>(c, select(65504.0, min(2.0 + dist, 65000.0), dist >= 0.0));
    }
    return vec4<f32>(c, 1.0);
}

// sf:TSR&MOTION_COVERAGE&FOLIAGE_VEL+
// One wind vector belongs to one leaf, not to every layer visible
// through its cutout. Only integrate layers that travel together to
// within a pixel. A passing object or a near branch needs its own history.
fn rs_leaf_support(wind_px: f32, parallax_px: f32, velocity_gap: f32, reactive: f32) -> f32 {
    let separation = max(wind_px, parallax_px);
    return (1. - smoothstep(.25, 1., separation)) * (1. - max(velocity_gap, reactive));
}
// sf:TSR&MOTION_COVERAGE+
// The history exception can recover a thin line missed by a jitter
// phase at rest. Once the footprint moves a pixel, the old colour
// must fit the current 3x3 range in every channel. In particular, two
// surfaces can have the same luminance but different chroma.
fn rs_room_sample(old: vec3f, low: vec3f, high: vec3f, speed: f32) -> vec3f {
    return mix(old, clamp(old, low, high), smoothstep(.1, 1., speed));
}

// Pixel separation in the previous image between the near and far
// layers on the same ray. Scale the far point by the reverse-depth
// ratio before projecting. Rotation alone leaves the layers aligned.
fn rs_parallax_px(near_clip: vec4f, travel_clip: vec4f, spread: f32, dims: vec2f) -> f32 {
    let far_clip = near_clip - travel_clip * spread;
    if (min(near_clip.w, far_clip.w) <= 1e-4) { return 1.; }
    let delta = near_clip.xy / near_clip.w - far_clip.xy / far_clip.w;
    return length(delta * .5 * dims);
}

// A thin feature can miss the entire current neighbourhood for one
// jitter phase. Only relax clipping on a tracked surface. Release the
// history when even the neighbourhood range cannot explain a light change.
fn rs_room_history(old_y: f32, low: f32, high: f32, speed: f32, confidence: f32, valid: f32) -> f32 {
    let outside = abs(old_y - clamp(old_y, low, high));
    let change = outside / max(max(old_y, high), 1e-5);
    let reliable = valid * smoothstep(.25, .75, confidence);
    let motion = smoothstep(.1, 2., speed);
    let feature = smoothstep(.05, .35, (high - low) / max(high, 1e-5));
    let limit = mix(mix(.45, .9, feature), .12, motion);
    return reliable * (1. - smoothstep(limit, limit * 1.5, change));
}

// With no reliable history at a moving silhouette, reconstruct a
// slightly wider pixel from the same nine taps. Preserve unit gain
// and the jitter centroid at every phase, including half-pixel shifts.
fn rs_motion_weight(ij: vec2f, phase: vec2f) -> f32 {
    let v = phase * phase + 0.43;
    let w = select(.5 * (v + ij * phase), 1. - v, ij == vec2f(0.));
    return w.x * w.y;
}

// Reversed depth is affine across a plane. Project the nine offsets onto
// x and y (each basis vector has squared length six). Only the residual
// can indicate a crease. A slanted flat wall must not trigger this path.
fn rs_crease_strength(moment: f32, gradient: vec2f, depth: f32, spread: f32) -> f32 {
    let residual = max(moment - dot(gradient, gradient) / 6., 0.);
    let rms = sqrt(residual) / max(3. * depth, 1e-8);
    return smoothstep(.00003, .0003, rms) * (1. - smoothstep(.065, .15, spread));
}

// The cross section stays three pixels wide. Its first moment follows
// the jitter, including as the nearest column changes along a tilted edge.
fn rs_crease_weight(i: i32, phase: f32, along: f32) -> f32 {
    let v = phase * phase + .55;
    let w = select(.5 * (v + f32(i) * phase), 1. - v, i == 0);
    return w * max(0., 1. - abs(along) / 5.);
}

fn rs_crease_depth(depth: f32, other: f32) -> f32 {
    return 1. - smoothstep(.0225, .045, abs(other - depth) / max(depth, 1e-8));
}

// A grazing face can appear as a broken line in a single jitter phase.
// Integrate its coverage along the depth contour in the current HDR
// image. Never extend the lifetime of a reprojected sample.
fn rs_crease_colour(p: vec2i, dims: vec2i, depth: f32, gradient: vec2f, jitter: vec2f, vol: vec4f, fallback: vec3f) -> vec3f {
    let vertical = abs(gradient.x) >= abs(gradient.y);
    let g = select(gradient.yx, gradient, vertical);
    let shift = select(jitter.yx, jitter, vertical);
    let slope = clamp(-g.y / select(1., g.x, abs(g.x) > 1e-9), -1., 1.);
    var total = vec3f(0.);
    var weight = 0.;
    for (var j = -5; j <= 5; j++) {
        let along = f32(j) - shift.y;
        let row = shift.x + slope * along;
        // A noisy 3x3 gradient cannot locate a second contour reliably.
        // Fade the ends before the search drifts two columns sideways.
        let taper = 1. - smoothstep(1., 2., abs(row - shift.x));
        if (taper <= 0.) { continue; }
        let column = round(row);
        for (var i = -1; i <= 1; i++) {
            let offset = vec2i(i32(column) + i, j);
            let q = p + select(offset.yx, offset, vertical);
            if (any(q < vec2i(0)) || any(q >= dims)) { continue; }
            let z = rs_crease_depth(depth, textureLoad(rs_depth, q, 0));
            if (z <= 0.) { continue; }
            let light = max(textureLoad(rs_hdr, q, 0).rgb, vec3f(0.));
            // Downweight isolated glints without giving black pixels
            // unbounded influence. Normalization preserves flat colour.
            let ratio = max(lk_luma(light), 0.) / max(lk_luma(fallback), 1e-5);
            let w = taper * z * rs_crease_weight(i, row - column, along) * inverseSqrt(1. + ratio);
            total += light * w;
            weight += w;
        }
    }
    let resolved = total / max(weight, 1e-6) * vol.a + vol.rgb;
    return mix(fallback, resolved, smoothstep(.25, 1., weight));
}

fn rs_room_coverage(p: vec2i, dims: vec2i, depth: f32, gradient: vec2f, jitter: vec2f, vol: vec4f,
                    scene: vec3f, colour: vec3f, footprint: vec3f, crease: f32) -> vec3f {
    if (crease <= 0.) { return max(colour + footprint, vec3f(0.)); }
    let pixel = scene + footprint;
    let aligned = rs_crease_colour(p, dims, depth, gradient, jitter, vol, pixel);
    return max(colour + footprint + crease * (aligned - pixel), vec3f(0.));
}

// sf:TSR&STABLE_EDGES+
// Reconstruct a native pixel from its jittered samples with a separable
// quadratic B-spline. Weights sum to one and their centroid is the jitter,
// so a constant or linear ramp doesn't pulse when the phase changes.
fn rs_coverage_weight(ij: vec2f, phase: vec2f) -> f32 {
    let p = .5 + ij * phase;
    let w = select(.5 * p * p, .75 - phase * phase, ij == vec2f(0.));
    return w.x * w.y;
}

fn rs_edge_support(direction: vec2f, low: f32, high: f32, reject: f32, subtle: bool) -> f32 {
    let span = high - low;
    let coherence = length(direction) / max(3. * span, 1e-8);
    let contrast = span / max(high, 1e-6);
    // Soft shadow boundaries have a small but directional luminance
    // change. Keep the motion and disocclusion veto at either contrast.
    if (subtle) {
        return smoothstep(.18, .58, coherence) * smoothstep(.01, .055, contrast) * (1. - reject);
    }
    return smoothstep(.30, .80, coherence) * smoothstep(.04, .20, contrast) * (1. - reject);
}
// sf:end

fn rs_resolve_impl(pos: vec4<f32>, out_conf: ptr<function, vec2<f32>>, pre_aa: bool) -> vec4<f32> {
    *out_conf = vec2<f32>(0.0, 0.0);
    let dims = rs_active_dims(textureDimensions(rs_hdr));
    var out_dims = dims;
    var p = vec2<i32>(pos.xy);
    var uv = pos.xy / vec2<f32>(dims);
    var ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    var tsr_on_flag = false;
// sf:TSR+
    tsr_on_flag = (u32(look.fog_color.w + 0.5) & 512u) != 0u;
// sf:end
// sf:TAA_POLISH|TAAU|TSR|DRS|SSAA|METALFX+
    var ssaa_on = false;
    var taau_on = false;
    var scene_f = pos.xy;
    var taau_conf = 1.0;
    if (!pre_aa) {
        out_dims = vec2<i32>(textureDimensions(rs_hist));
        ssaa_on = SF_SSAA && (dims.x > out_dims.x || dims.y > out_dims.y);
        taau_on = (SF_TAAU || SF_TSR || SF_DRS) && !ssaa_on && any(dims != out_dims);
        uv = pos.xy / vec2<f32>(out_dims);
        scene_f = uv * vec2<f32>(dims);
        p = clamp(vec2<i32>(floor(scene_f)), vec2<i32>(0), dims - 1);
        let uv_p = select(uv, (vec2<f32>(p) + 0.5) / vec2<f32>(dims), taau_on || ssaa_on);
        ndc = vec2<f32>(uv_p.x * 2.0 - 1.0, 1.0 - uv_p.y * 2.0);
    } else {
        p = clamp(vec2<i32>(pos.xy), vec2<i32>(0), dims - 1);
        uv = (vec2<f32>(p) + 0.5) / vec2<f32>(dims);
        ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    }
// sf:end
    let d = textureLoad(rs_depth, p, 0);
    var dist = -1.0;
    var rel: vec3<f32>;
    if (d > 0.0) {
        let w = look.inv_view_proj * vec4<f32>(ndc, d, 1.0);
        rel = w.xyz / w.w;
        dist = length(rel);
        // the far land past the far plane, as the volume pass reads it
        // (depth 1e-9 / view depth, DEPTH_K): without it the depth-aware
        // upsample found no volume texel at the far hills' distance and they
        // took no fog or aerial perspective.
        let fwd_cos = max(dot(normalize(rel), look.cam_fwd.xyz), 1e-3);
        let far_d = 1e-9 / d / fwd_cos;
        if (far_d > dist) {
            dist = far_d;
            rel = normalize(rel) * far_d;
        }
    } else {
        let w = look.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
        rel = normalize(w.xyz / w.w) * 1e5;
    }
    // The sea's surface, not what lies under it (the water pass does not write
    // depth): the volume's distance there and the point the history is
    // reprojected from.
    let ray = normalize(rel);
    let sea_t = sky_air_end(skyu.eye.y, ray.y, 1e9);
    if (sea_t < 1e8 && (dist < 0.0 || sea_t < dist)) {
        dist = sea_t;
        rel = ray * sea_t;
    }
    let gl_in = clamp(look.lx[17].w, 0.0, 1.0);
    var vol = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (skyu.flags.w == 1u) {
        vol = rs_aaa_vol(rs_volume(uv, dist, ray), uv, dist, ray, d, sea_t);
        vol = rs_photo_golden_vol(vol, dist, ray, d, sea_t);
        if (d > 0.0 && gl_in > 0.0) {
            // (`--garage-enclosure`) outdoor atmospheric aerial/marine haze does not fill a covered
            // parking deck (0..180 m); restore smoothly past the garage footprint (180..420 m) so
            // distant skyline buildings seen through open perimeter bays keep full aerial perspective.
            let gl_keep = mix(1.0, smoothstep(180.0, 420.0, dist), gl_in);
            vol = vec4<f32>(vol.rgb * gl_keep, mix(1.0, vol.a, gl_keep));
            if (SF_GARAGE_CINEMATIC) {
                // (`--garage-cinematic`) subtle midground depth separation across long covered aisles
                // (16..120 m, zero foreground black lift < 16 m, auto-scaled to camera exposure).
                let gl_haze = smoothstep(16.0, 120.0, dist) * (1.0 - smoothstep(180.0, 360.0, dist)) * gl_in * 0.075;
                let gl_haze_col = vec3<f32>(0.92, 0.96, 1.03) * (select(0.034, 0.0, TRUE_SOURCES) / max(look.key.w, 1e-4));
                vol = vec4<f32>(vol.rgb + gl_haze_col * gl_haze, vol.a * (1.0 - gl_haze));
            }
        }
    }
    var c = rs_scene(p, dims, vol);
    if (SF_PHOTO_TONEMAP && d <= 0.0 && sea_t >= 1e8) {
        c = rs_photo_sky(c, ray);
    }
    // Tap 4 in each temporal 3x3 uses this exact scene colour and depth. Keep it
    // before spatial filtering or lens effects so history retains all nine weights.
    let center_scene = c;
// sf:SSAA+
    if (ssaa_on) {
        // Gameplay SSAA (`render_scale > 1.0`, up to `2.0x`): separable Mitchell-Netravali
        // (`B = 1/3, C = 1/3`) downsample in Karis `rs_tm` space covering the full
        // `render_size / out_size` support, lazily caching opposite-side `alt_vol` at most
        // once on sky/geometry boundaries and clamping to the inner-core bounding box
        // (`|delta| <= 0.85`) for zero ringing halos. Runs before TSR/TAA/early-exit so
        // TSR, TAA, CMAA2, and Off all receive the crisp supersampled image.
        let scale = vec2<f32>(dims) / vec2<f32>(out_dims);
        let rad = select(2, 3, max(scale.x, scale.y) > 1.65);
        let ssaa_jit = select(vec2<f32>(0.0), vec2<f32>(skyu.jitter.x * 0.5, -skyu.jitter.y * 0.5) * vec2<f32>(dims), skyu.taa.x >= 0.5);
        let base_p = vec2<i32>(floor(scene_f - vec2<f32>(0.5)));
        var s_acc = vec3<f32>(0.0);
        var s_w = 0.0;
        var lo_c = vec3<f32>(1e6);
        var hi_c = vec3<f32>(-1e6);
        var has_core = false;
        var alt_vol = vol;
        var has_alt_vol = false;
        for (var oy = -rad; oy <= rad + 1; oy = oy + 1) {
            let dy = (f32(base_p.y + oy) + 0.5 - ssaa_jit.y - scene_f.y) / scale.y;
            let wy = rs_mitchell(dy);
            if (wy == 0.0) {
                continue;
            }
            let qy = clamp(base_p.y + oy, 0, dims.y - 1);
            for (var ox = -rad; ox <= rad + 1; ox = ox + 1) {
                let dx = (f32(base_p.x + ox) + 0.5 - ssaa_jit.x - scene_f.x) / scale.x;
                let wx = rs_mitchell(dx);
                if (wx == 0.0) {
                    continue;
                }
                let q = vec2<i32>(clamp(base_p.x + ox, 0, dims.x - 1), qy);
                let dn = textureLoad(rs_depth, q, 0);
                var vn = vol;
                if (skyu.flags.w == 1u && (dn > 0.0) != (d > 0.0)) {
                    if (!has_alt_vol) {
                        let uv_n = (vec2<f32>(q) + 0.5) / vec2<f32>(dims);
                        var d_n = select(-1.0, dist, dn > 0.0);
                        if (dn > 0.0 && d_n < 0.0) {
                            let qndc = vec2<f32>(uv_n.x * 2.0 - 1.0, 1.0 - uv_n.y * 2.0);
                            let qw = look.inv_view_proj * vec4<f32>(qndc, dn, 1.0);
                            let qrel = qw.xyz / qw.w;
                            d_n = length(qrel);
                            let qfwd = max(dot(normalize(qrel), look.cam_fwd.xyz), 1e-3);
                            d_n = max(d_n, 1e-9 / dn / qfwd);
                        }
                        alt_vol = rs_aaa_vol(rs_volume(uv_n, d_n, ray), uv_n, d_n, ray, dn, sea_t);
                        alt_vol = rs_photo_golden_vol(alt_vol, d_n, ray, dn, sea_t);
                        if (dn > 0.0 && gl_in > 0.0) {
                            let gl_keep_n = mix(1.0, smoothstep(180.0, 420.0, d_n), gl_in);
                            alt_vol = vec4<f32>(alt_vol.rgb * gl_keep_n, mix(1.0, alt_vol.a, gl_keep_n));
                        }
                        has_alt_vol = true;
                    }
                    vn = alt_vol;
                }
                var sc = rs_scene(q, dims, vn);
                if (SF_PHOTO_TONEMAP && dn <= 0.0 && sea_t >= 1e8) {
                    sc = rs_photo_sky(sc, ray);
                }
                let s_tm = rs_tm(sc);
                let w = wx * wy;
                s_acc = s_acc + s_tm * w;
                s_w = s_w + w;
                if (abs(dx) <= 0.85 && abs(dy) <= 0.85) {
                    lo_c = min(lo_c, s_tm);
                    hi_c = max(hi_c, s_tm);
                    has_core = true;
                }
            }
        }
        if (s_w > 1e-4) {
            var s_res = s_acc / s_w;
            if (has_core) {
                s_res = clamp(s_res, lo_c, hi_c);
            }
            let c_ss = max(rs_itm(s_res), vec3<f32>(0.0));
            if (!any(c_ss != c_ss)) {
                c = c_ss;
            }
        }
    }
// sf:end
// sf:TSR+
    let c_before_chroma = c;
// sf:end
    // (`--spectral-air`) the clear air's transmittance colour on what it lets through (the blue
    // scattered out first); `--air-lens` carries its own (`rs_air_chroma`, below)
    if (skyu.flags.w == 1u && rs_spectral_air_on() && dist > 0.0 && dist < 1e8 && skyu.atmo2.x > 0.5
        && !(SF_AIR_LENS && SF_CINEMATIC && sky_on(skyu.flags.x, SKY_CINEMATIC))) {
        let sc = max(textureLoad(rs_hdr, p, 0).rgb, vec3<f32>(0.0)) * vol.a;
        c = c + sc * (rs_spectral_air_chroma(dist, ray, vol.a) - vec3<f32>(1.0));
    }
// sf:AIR_LENS+
    // (`--air-lens`) the transmittance's colour (`rs_air_chroma`) on what the air lets through
    if (skyu.flags.w == 1u && dist > 0.0 && SF_CINEMATIC && sky_on(skyu.flags.x, SKY_CINEMATIC) && skyu.atmo2.x > 0.5) {
        let sc = max(textureLoad(rs_hdr, p, 0).rgb, vec3<f32>(0.0)) * vol.a;
        c = c + sc * (rs_air_chroma(dist, ray) - vec3<f32>(1.0));
    }
// sf:end
// sf:TSR+
    let chroma_delta = c - c_before_chroma;
// sf:end
// sf:TAAU|DRS+
    if (taau_on && !(tsr_on_flag && skyu.taa.x >= 0.5)) {
        if (skyu.taa.x < 0.5) {
            // Non-temporal spatial upscale (`CMAA2` / `Off` at `render_scale < 1.0`):
            // 12-tap EASU-shaped Lanczos2 filter in Karis-tonemapped space with depth-edge
            // weighting and strict 2x2 bilinear bounding-box anti-ringing clamp.
            let base_s = vec2<i32>(floor(scene_f - vec2<f32>(0.5)));
            var s_acc = vec3<f32>(0.0);
            var s_w = 0.0;
            var lo2 = vec3<f32>(1e6);
            var hi2 = vec3<f32>(-1e6);
            var has_core = false;
            for (var oy = -1; oy <= 2; oy = oy + 1) {
                for (var ox = -1; ox <= 2; ox = ox + 1) {
                    let outer_corner = (ox == -1 || ox == 2) && (oy == -1 || oy == 2);
                    if (outer_corner) {
                        continue;
                    }
                    let q = clamp(base_s + vec2<i32>(ox, oy), vec2<i32>(0), dims - 1);
                    let q_pos = vec2<f32>(q) + 0.5;
                    let delta = q_pos - scene_f;
                    let kw = rs_lanczos2(delta.x) * rs_lanczos2(delta.y);
                    let dn = textureLoad(rs_depth, q, 0);
                    var dw = 1.0;
                    if ((dn > 0.0) != (d > 0.0)) {
                        dw = 0.06;
                    } else if (d > 0.0 && dn > 0.0) {
                        let rel_d = abs(dn - d) / max(max(dn, d), 1e-5);
                        dw = exp(-rel_d * 6.0);
                    }
                    var vn = vol;
                    if (skyu.flags.w == 1u && (dn > 0.0) != (d > 0.0)) {
                        let d_n = select(-1.0, dist, dn > 0.0);
                        let uv_n = (vec2<f32>(q) + 0.5) / vec2<f32>(dims);
                        vn = rs_aaa_vol(rs_volume(uv_n, d_n, ray), uv_n, d_n, ray, dn, sea_t);
                        vn = rs_photo_golden_vol(vn, d_n, ray, dn, sea_t);
                        if (dn > 0.0 && gl_in > 0.0) {
                            let gl_keep_n = mix(1.0, smoothstep(180.0, 420.0, d_n), gl_in);
                            vn = vec4<f32>(vn.rgb * gl_keep_n, mix(1.0, vn.a, gl_keep_n));
                        }
                    }
                    var sc = rs_scene(q, dims, vn);
                    if (SF_PHOTO_TONEMAP && dn <= 0.0 && sea_t >= 1e8) {
                        sc = rs_photo_sky(sc, ray);
                    }
                    let s_tm = rs_tm(sc);
                    let w = kw * dw;
                    s_acc = s_acc + s_tm * w;
                    s_w = s_w + w;
                    if (ox >= 0 && ox <= 1 && oy >= 0 && oy <= 1) {
                        lo2 = min(lo2, s_tm);
                        hi2 = max(hi2, s_tm);
                        has_core = true;
                    }
                }
            }
            if (s_w > 1e-5) {
                var s_res = s_acc / s_w;
                if (has_core) {
                    s_res = clamp(s_res, lo2, hi2);
                }
                let c_up = rs_itm(max(s_res, vec3<f32>(0.0)));
                if (!any(c_up != c_up)) {
                    c = c_up;
                }
            }
            taau_conf = 1.0;
        } else {
            // Legacy TAAU path (`--taau --no-tsr`): jitter-aware 3x3 Gaussian upsample centered on
            // this native output pixel's unjittered render-space coordinate. Skipped when TSR is on.
            let jit_px = vec2<f32>(skyu.jitter.x * 0.5, -skyu.jitter.y * 0.5) * vec2<f32>(dims);
            var u_acc = vec3<f32>(0.0);
            var u_w = 0.0;
            var w_peak = 0.0;
            for (var k = 0; k < 9; k = k + 1) {
                let o = vec2<i32>(k % 3 - 1, k / 3 - 1);
                let q = clamp(p + o, vec2<i32>(0), dims - 1);
                let q_pos = vec2<f32>(q) + 0.5 - jit_px;
                let delta = q_pos - scene_f;
                let kw = exp(-2.2 * dot(delta, delta));
                let dn = textureLoad(rs_depth, q, 0);
                var dw = 1.0;
                if ((dn > 0.0) != (d > 0.0)) {
                    dw = 0.08;
                } else if (d > 0.0 && dn > 0.0) {
                    let rel_d = abs(dn - d) / max(max(dn, d), 1e-5);
                    dw = exp(-rel_d * 6.0);
                }
                var vn = vol;
                if (skyu.flags.w == 1u && (dn > 0.0) != (d > 0.0)) {
                    let d_n = select(-1.0, dist, dn > 0.0);
                    let uv_n = (vec2<f32>(q) + 0.5) / vec2<f32>(dims);
                    vn = rs_aaa_vol(rs_volume(uv_n, d_n, ray), uv_n, d_n, ray, dn, sea_t);
                    vn = rs_photo_golden_vol(vn, d_n, ray, dn, sea_t);
                    if (dn > 0.0 && gl_in > 0.0) {
                        let gl_keep_n = mix(1.0, smoothstep(180.0, 420.0, d_n), gl_in);
                        vn = vec4<f32>(vn.rgb * gl_keep_n, mix(1.0, vn.a, gl_keep_n));
                    }
                }
                var sc = rs_scene(q, dims, vn);
                if (SF_PHOTO_TONEMAP && dn <= 0.0 && sea_t >= 1e8) {
                    sc = rs_photo_sky(sc, ray);
                }
                let w = kw * dw;
                u_acc = u_acc + rs_tm(sc) * w;
                u_w = u_w + w;
                w_peak = max(w_peak, kw);
            }
            if (u_w > 1e-5) {
                c = rs_itm(u_acc / u_w);
            }
            taau_conf = clamp(w_peak, 0.0, 1.0);
        }
    }
// sf:end
    if (skyu.cirrus.z > 2.5 && d > 0.0 && sea_t > dist) {
        c = max(c + rs_heat_shimmer_cs(p, dims, uv, d, dist, ray, rel, sea_t, vol.a), vec3<f32>(0.0));
    }
// sf:TSR+
    let c_before_fullres = c;
// sf:end
    // the sun's disc (0.533 deg, limb-darkened, a one-pixel edge) at full
    // resolution, behind the share of it the volume lets through (its depth texel
    // stores -1 - that share over the sky): drawn in the volume at half resolution
    // and blended over frames it was a soft smudge, and at sunset it was gone.
    // (`--spectral-sky`) `sun_opt` tracks the added solar disc + atmospheric halo
    // so TAA's 3x3 variance box preserves full solar HDR radiance (driving natural
    // bloom, halation, veiling glare, starburst, and building-edge light wrap).
    var sun_opt = vec3<f32>(0.0);
    if (d <= 0.0 && sea_t >= 1e8 && skyu.atmo2.x > 0.5) {
        let r = 0.2667 * 0.0174533;
        let px = 0.035 * 0.0174533;
        // flattened by refraction near the horizon (the vertical radius 0.82 of
        // the horizontal at the horizon, round again by 3.5 deg up): the angle from the
        // centre with its vertical part stretched by 1 / that.
        let su = look.sun.xyz;
        // seen through the air's refraction (Bennett: ~0.57 deg at the horizon, 0.1 at
        // 5 deg): at 19.1 h the sun's true centre is under the horizon but the disc sits on it.
        let el_t = asin(clamp(su.y, -1.0, 1.0)) * 57.29578;
        let refr = 1.0 / tan((max(el_t, -1.5) + 7.31 / (max(el_t, -1.5) + 4.4)) * 0.0174533) / 60.0;
        let el_s = (el_t + refr) * 0.0174533;
        let dv = asin(clamp(ray.y, -1.0, 1.0)) - el_s;
        let dz = acos(clamp(dot(normalize(ray.xz + vec2<f32>(1e-7, 0.0)), normalize(su.xz + vec2<f32>(1e-7, 0.0))), -1.0, 1.0)) * cos(el_s);
        let fl = mix(0.82, 1.0, smoothstep(0.0, 0.06, su.y));
        let ang = sqrt(dz * dz + (dv / fl) * (dv / fl));
        let vol_clouds = sky_vol_clouds_on(skyu.cirrus);
        let spec_sky_sun = rs_spectral_sky_on();
        let beam_vis = smoothstep(0.15, 0.6, skyu.cloud1.w);
        let sun_halo_reach = select(0.22, 0.44, spec_sky_sun);
        if (ang < r + px || ((vol_clouds || spec_sky_sun) && ang < sun_halo_reach && el_s > -0.015 && beam_vis > 0.001)) {
            let vd = rs_active_dims(textureDimensions(rs_volz));
            let q = clamp(vec2<i32>(uv * vec2<f32>(vd)), vec2<i32>(0), vd - 1);
            // Smooth 2x2 bilinear sky transmittance when `--volumetric-clouds` is on so the sun disc
            // and corona feather cleanly around crisp cloud edges without half-res staircase edges.
            var raw_td = clamp(-textureLoad(rs_volz, q, 0).r - 1.0, 0.0, 1.0);
            if (vol_clouds) {
                let hv = uv * vec2<f32>(vd) - 0.5;
                let bi = vec2<i32>(floor(hv));
                let bf = fract(hv);
                var td_acc = 0.0;
                var td_w = 0.0;
                for (var k = 0; k < 4; k = k + 1) {
                    let o = vec2<i32>(k & 1, k >> 1);
                    let qp = clamp(bi + o, vec2<i32>(0), vd - 1);
                    let zv = textureLoad(rs_volz, qp, 0).r;
                    if (zv < 0.0) {
                        let bw = select(1.0 - bf.x, bf.x, o.x == 1) * select(1.0 - bf.y, bf.y, o.y == 1);
                        td_acc = td_acc + clamp(-zv - 1.0, 0.0, 1.0) * bw;
                        td_w = td_w + bw;
                    }
                }
                if (td_w > 1e-4) {
                    raw_td = td_acc / td_w;
                }
            }
            let floor_td = select(0.35 * (1.0 - smoothstep(0.75, 0.9, skyu.cloud0.z)), 0.0, vol_clouds);
            let td = max(raw_td, floor_td) * beam_vis;
            let tr = at_sun(rs_trans, rs_lin, skyu.eye.y, max(sin(el_s), 0.0005)) * (230.0 * (1.0 - look.sources.x)); // (the sun's disc, a real source)
            let dc = mix(tr, vec3<f32>(lk_luma(tr)), 0.75 * smoothstep(0.0, 0.08, look.sun.y)) * smoothstep(-0.0075, -0.002, el_s);
            let dl = lk_luma(dc);
            if (ang < r + px) {
                let x = clamp(ang / r, 0.0, 1.0);
                let limb = 1.0 - 0.6 * (1.0 - sqrt(max(1.0 - x * x, 0.0)));
                var dc2 = dc * (max(dl, 80.0 * lk_luma(c)) / max(dl, 1e-6));
                let pk = max(max(dc2.r, dc2.g), dc2.b);
                dc2 = mix(dc2, vec3<f32>(pk), 0.55 * (1.0 - smoothstep(0.3, 0.9, x)));
                if (spec_sky_sun) {
                    // (`--spectral-sky`) Exposure-calibrated radiant solar disc (~34..115x exposed
                    // above middle grey, attenuated by physical atmospheric transmittance `tr`):
                    // shines authentically bright at character/street eye level and drives
                    // `cam_flare()` veiling glare, starburst, `cam_spikes()`, and building-edge
                    // light wrap whenever the disc is unobstructed (auto-zero behind buildings).
                    let inv_exp_s = 1.0 / max(look.key.w, 0.02);
                    let atten_s = clamp(lk_luma(tr) / 110.0, 0.22, 1.0);
                    // Apply the low-sun limit after air attenuation. Multiplying
                    // the limit by transmittance again made the clear disc as
                    // dim as its halo. Clouds still attenuate it through td.
                    let clear_peak = mix(34.0, 115.0, smoothstep(0.03, 0.25, su.y));
                    let target_pk = max(34.0, clear_peak * atten_s) * inv_exp_s;
                    dc2 = dc2 * (target_pk / max(pk, 1e-6));
                } else if (skyu.cirrus.z > 2.5 && su.y > 0.04) {
                    // (`--cloud-sculpt`) Soft-cap unoccluded golden-hour sun disc peak HDR radiance
                    // (~14 HDR units) so the disc renders crisp pure white with a tight optical rim
                    // instead of blasting a 500px 6-mip bloom + halation ball (`08` twilight untouched).
                    let disc_w = smoothstep(0.04, 0.16, su.y);
                    let soft_pk = 14.0 * pk / max(14.0 + pk, 1e-6);
                    dc2 = dc2 * mix(1.0, soft_pk / max(pk, 1e-6), disc_w);
                }
                // Strictly ascending smoothstep under `--spectral-sky` avoids Apple Metal MSL UB
                // on `smoothstep(r + px, r - px, ang)` which otherwise zeroes the solar disc & `sun_e`.
                let disc_edge = select(smoothstep(r + px, r - px, ang), 1.0 - smoothstep(r - px, r + px, ang), spec_sky_sun);
                let disc_add = select(dc2, vec3<f32>(0.0), dl <= 0.0) * limb * disc_edge * td;
                if (spec_sky_sun) {
                    sun_opt = sun_opt + disc_add;
                }
                c = c + disc_add;
            }
            if ((vol_clouds || spec_sky_sun) && dl > 0.0) {
                // Physical atmospheric Mie solar corona & diffraction halo anchored to solar
                // transmittance `dc` (strictly occluded behind clouds & buildings via `sun_td`).
                let su_h = max(length(su.xz), 1e-6);
                let sun_app = vec3<f32>(su.x / su_h * cos(el_s), sin(el_s), su.z / su_h * cos(el_s));
                var sun_td = raw_td;
                let sclip = skyu.vp * vec4<f32>(skyu.eye.xyz + sun_app * 1e5, 1.0);
                if (sclip.w > 1e-3) {
                    let suv = vec2<f32>(sclip.x / sclip.w * 0.5 + 0.5, 0.5 - sclip.y / sclip.w * 0.5);
                    if (all(suv >= vec2<f32>(0.0)) && all(suv <= vec2<f32>(1.0))) {
                        let sq = clamp(vec2<i32>(suv * vec2<f32>(vd)), vec2<i32>(0), vd - 1);
                        let sz = textureLoad(rs_volz, sq, 0).r;
                        sun_td = select(0.0, clamp(-sz - 1.0, 0.0, 1.0), sz < 0.0);
                    }
                }
                if (spec_sky_sun) {
                    // (`--spectral-sky`) Luminous 3-lobe atmospheric solar halo + subtle 22 deg
                    // cirrus ice-crystal halo so looking toward the sun at street/character level
                    // feels genuinely radiant and dazzling without washing out golden-hour/sunset sky.
                    let c_ang_w = 1.0 - smoothstep(0.008, 0.085, ang);
                    let corona_td = mix(raw_td * 0.48, max(sun_td, raw_td * 0.35), c_ang_w) * beam_vis;
                    let rim_ang = max(ang - r * 0.85, 0.0);
                    let hi_sun_w = smoothstep(0.05, 0.30, su.y);
                    let inner = exp(-rim_ang / mix(0.0048, 0.0068, hi_sun_w)) * mix(0.11, 0.24, hi_sun_w);
                    let mid = exp(-rim_ang / mix(0.018, 0.032, hi_sun_w)) * mix(0.0095, 0.025, hi_sun_w);
                    let outer_fade = 1.0 - smoothstep(0.11, 0.26, ang);
                    let outer = exp(-rim_ang / 0.092) * mix(0.0009, 0.0028, hi_sun_w) * outer_fade;
                    let inv_exp_h = 1.0 / max(look.key.w, 0.02);
                    let dl_halo = clamp(dl, 7.0 * inv_exp_h, 22.0 * inv_exp_h);
                    let sun_col = mix(tr / max(lk_luma(tr), 1e-4), vec3<f32>(1.0), mix(0.28, 0.74, hi_sun_w));
                    var halo_add = sun_col * (dl_halo * (inner + mid + outer));
                    // Whisper-subtle 22 deg hexagonal ice-crystal solar halo when high cirrus is present.
                    let ang_deg_s = ang * 57.29578;
                    let ice_s = smoothstep(0.06, 0.28, skyu.cirrus.y + skyu.cloud1.z) * smoothstep(0.08, 0.30, su.y);
                    if (ice_s > 0.001 && ang_deg_s > 20.4 && ang_deg_s < 25.8) {
                        let o_cut = 1.0 - smoothstep(23.2, 25.8, ang_deg_s);
                        let hr = smoothstep(20.8, 21.8, ang_deg_s) * exp(-max(ang_deg_s - 21.75, 0.0) / 1.55) * o_cut;
                        let hg = smoothstep(21.15, 22.15, ang_deg_s) * exp(-max(ang_deg_s - 22.05, 0.0) / 1.65) * o_cut;
                        let hb = smoothstep(21.5, 22.5, ang_deg_s) * exp(-max(ang_deg_s - 22.4, 0.0) / 1.75) * o_cut;
                        let pr_s = vec3<f32>(hr, hg, hb);
                        let h_col = mix(vec3<f32>(lk_luma(pr_s)), pr_s, 0.32);
                        halo_add = halo_add + h_col * (ice_s * 0.022 * inv_exp_h * smoothstep(0.15, 0.75, sun_td));
                    }
                    let halo_term = halo_add * (corona_td * smoothstep(-0.012, 0.005, el_s));
                    sun_opt = sun_opt + halo_term;
                    c = c + halo_term;
                } else {
                    let cs_on = skyu.cirrus.z > 2.5;
                    let c_ang_w = select(smoothstep(0.06, 0.006, ang), 1.0 - smoothstep(0.006, 0.06, ang), cs_on);
                    let corona_td = mix(raw_td * 0.40, max(sun_td, raw_td * 0.30), c_ang_w) * beam_vis;
                    let rim_ang = max(ang - r * 0.85, 0.0);
                    // (`--cloud-sculpt`) Compact optical diffraction aureole so golden-hour and sunset
                    // sun discs radiate cleanly without flooding the surrounding sky or bloom pyramid.
                    let cs_hi_tame = select(1.0, mix(1.0, 0.24, smoothstep(0.05, 0.18, su.y)), cs_on);
                    let inner = exp(-rim_ang / select(0.0055, 0.0032, cs_on)) * select(0.075, 0.036 * cs_hi_tame, cs_on);
                    let mid = exp(-rim_ang / select(0.026, 0.0095, cs_on)) * select(0.0075, 0.0018 * cs_hi_tame, cs_on);
                    let outer_fade = select(smoothstep(0.22, 0.08, ang), 1.0 - smoothstep(0.018, 0.062, ang), cs_on);
                    let outer = exp(-rim_ang / select(0.085, 0.022, cs_on)) * select(0.0011, 0.00008 * cs_hi_tame, cs_on) * outer_fade;
                    let sun_col = mix(tr / max(lk_luma(tr), 1e-4), vec3<f32>(1.0), select(0.35, 0.20, cs_on) * smoothstep(0.0, 0.18, su.y));
                    c = c + sun_col * dl * (inner + mid + outer) * corona_td * smoothstep(-0.012, 0.004, el_s);
                }
            }
        }
    }
    var lunar_opt = vec3<f32>(0.0);
    if (d <= 0.0 && sea_t >= 1e8 && skyu.moon.w > 0.0) {
        if (rs_spectral_sky_on() && skyu.moon.y > -0.025 && ray.y > -0.02) {
            lunar_opt = rs_spectral_moon(ray, uv, c);
            c = c + lunar_opt;
        } else if (skyu.cirrus.z > 2.5 && skyu.night.z > 0.35 && skyu.moon.y > 0.02 && ray.y > 0.0) {
            lunar_opt = rs_lunar_optics_cs(ray, uv);
            c = c + lunar_opt;
        }
    }
    // Full-resolution forked sky lightning channel (`--volumetric-clouds` during active live
    // storm strikes `skyu.wind.w > 0.05`; zero cost outside active thunderstorm flashes).
    if (d <= 0.0 && sea_t >= 1e8 && sky_vol_clouds_on(skyu.cirrus) && skyu.wet.z >= 19.0 && skyu.wind.w > 0.05 && ray.y > 0.0) {
        let slot = floor(skyu.eye.w / 6.0);
        let h_az = fract(sin(slot * 12.9898 + 4.1414) * 43758.5453);
        let h_dist = fract(sin(slot * 78.233 + 1.917) * 43758.5453);
        let fwd_h = normalize(vec2<f32>(skyu.cam_fwd.x, skyu.cam_fwd.z) + vec2<f32>(1e-4, 0.0));
        let rgt_h = vec2<f32>(-fwd_h.y, fwd_h.x);
        let b_dist = mix(1900.0, 3800.0, h_dist);
        let b_base = skyu.eye.xz + fwd_h * b_dist + rgt_h * ((h_az - 0.5) * 1600.0);
        let rel_b = b_base - skyu.eye.xz;
        let b_dir = normalize(rel_b);
        let b_perp = vec2<f32>(-b_dir.y, b_dir.x);
        let r_hz = normalize(ray.xz + vec2<f32>(1e-6, 0.0));
        let along_cos = dot(r_hz, b_dir);
        if (along_cos > 0.96) {
            let b_top_y = skyu.cloud0.x + 80.0;
            let ray_y_at_b = skyu.eye.y + ray.y * length(rel_b) / max(along_cos, 0.1);
            if (ray_y_at_b > 0.0 && ray_y_at_b < b_top_y) {
                let u_y = clamp(ray_y_at_b / max(b_top_y, 1.0), 0.0, 1.0);
                // Multi-octave piecewise-kinked jagged lightning channel + upper secondary fork.
                let zig = sin(u_y * 19.0 + slot * 3.1) * 58.0
                    + sin(u_y * 47.0 - slot * 7.3) * 24.0
                    + sin(u_y * 113.0 + slot * 11.7) * 9.0;
                let lat_m = dot(r_hz, b_perp) * length(rel_b);
                let d_main = abs(lat_m - zig);
                // Secondary fork peeling off mid-channel downward.
                let fork_s = clamp((0.68 - u_y) * 1.8, 0.0, 1.0);
                let fork_x = zig + fork_s * 145.0 + sin(u_y * 61.0 + slot * 5.9) * 16.0;
                let d_fork = abs(lat_m - fork_x);
                let main_core = exp(-d_main * 0.34) * 1.4 + exp(-d_main * 0.055) * 0.32;
                let fork_core = (exp(-d_fork * 0.42) * 0.75 + exp(-d_fork * 0.08) * 0.14) * smoothstep(0.68, 0.56, u_y) * smoothstep(0.16, 0.34, u_y);
                let end_fade = smoothstep(0.0, 0.06, u_y) * smoothstep(1.0, 0.88, u_y);
                let bolt = (main_core + fork_core) * end_fade * skyu.wind.w;
                let bolt_col = mix(vec3<f32>(0.55, 0.78, 1.45), vec3<f32>(1.15, 1.22, 1.40), smoothstep(0.25, 0.9, bolt));
                c = c + bolt_col * bolt * 3.2;
            }
        }
    }
    // (lighting, `--lit-fog`) the lit fog in front of the pixel (and of the sun's disc); the
    // neighbourhood below takes it too, so the history is clipped to a box that holds it.
    let lit = rs_lit_fog(uv, dist, ray) * select(1.0, mix(1.0, smoothstep(180.0, 420.0, dist), gl_in), d > 0.0 && gl_in > 0.0);
    c = c + lit;
// sf:TSR+
    let fullres_add = select(c - c_before_fullres, lit, any(c != c) || any(c_before_fullres != c_before_fullres));
// sf:end
    if (any(c != c)) {
        c = vec3<f32>(0.0);
    }
// sf:METALFX&MOTION_VECTORS|TSR&MOTION_VECTORS|TAA_POLISH&MOTION_VECTORS+
    if (pre_aa) {
        return rs_out(rs_vel_debug(max(c, vec3<f32>(0.0)), p, dims), dist);
    }
// sf:METALFX&!MOTION_VECTORS|TSR&!MOTION_VECTORS|TAA_POLISH&!MOTION_VECTORS+
    if (pre_aa) {
        return rs_out(max(c, vec3<f32>(0.0)), dist);
    }
// sf:end
// sf:TSR+
    if (tsr_on_flag && skyu.taa.x >= 0.5) {
        // Pure-WGSL TSR core:
        // Single unified 3x3 neighborhood loop (9 loads total) computing:
        //   1. Jitter-aligned Blackman-Harris reconstruction with depth-edge & Karis luma weighting;
        //   2. Rounded YCoCg moments (9-tap box + 5-tap cross) + min/max for variance clipping & contrast;
        //   3. Reverse-Z closest-depth (max) velocity dilation;
        //   4. Per-pixel History Confidence (R) & Thin-Detail Lock (G) accumulation with clean resets.
        let jit_px = vec2<f32>(skyu.jitter.x * 0.5, -skyu.jitter.y * 0.5) * vec2<f32>(dims);
        var best_p = p;
        var best_d = d;
        var d_min = d;
        var m1 = vec3<f32>(0.0);
        var m2 = vec3<f32>(0.0);
        var c1 = vec3<f32>(0.0);
        var c2 = vec3<f32>(0.0);
        var c_min = vec3<f32>(1e6);
        var c_max = vec3<f32>(-1e6);
        var u_acc = vec3<f32>(0.0);
// sf:TSR&STABLE_EDGES+
        var coverage_delta = vec3f(0.);
// sf:TSR&MOTION_COVERAGE+
        var motion_delta = vec3f(0.);
        var depth_gradient = vec2f(0.);
        var depth_moment = 0.;
        var crease = 0.;
// sf:TSR&STABLE_EDGES+
        var edge_direction = vec2f(0.);
        let native_aa = !taau_on && !ssaa_on;
// sf:TSR+
        var u_w = 0.0;
        var w_center = 0.0;
        let nb_step = select(vec2<i32>(1), max(vec2<i32>(1), vec2<i32>(round(vec2<f32>(dims) / vec2<f32>(out_dims)))), ssaa_on);
        for (var k = 0; k < 9; k = k + 1) {
            let ox = k % 3 - 1;
            let oy = k / 3 - 1;
            let q = clamp(p + vec2<i32>(ox, oy) * nb_step, vec2<i32>(0), dims - 1);
            var dn = d;
            var sn_rgb = center_scene;
            if (k != 4) {
                dn = textureLoad(rs_depth, q, 0);
                if (dn > best_d) {
                    best_d = dn;
                    best_p = q;
                }
                d_min = min(d_min, dn);
                var vn = vol;
                if (skyu.flags.w == 1u && (dn > 0.0) != (d > 0.0)) {
                    let d_n = select(-1.0, dist, dn > 0.0);
                    let uv_n = (vec2<f32>(q) + 0.5) / vec2<f32>(dims);
                    vn = rs_aaa_vol(rs_volume(uv_n, d_n, ray), uv_n, d_n, ray, dn, sea_t);
                    vn = rs_photo_golden_vol(vn, d_n, ray, dn, sea_t);
                    if (dn > 0.0 && gl_in > 0.0) {
                        let gl_keep_n = mix(1.0, smoothstep(180.0, 420.0, d_n), gl_in);
                        vn = vec4<f32>(vn.rgb * gl_keep_n, mix(1.0, vn.a, gl_keep_n));
                    }
                }
                sn_rgb = rs_scene(q, dims, vn);
                if (SF_PHOTO_TONEMAP && dn <= 0.0 && sea_t >= 1e8) {
                    sn_rgb = rs_photo_sky(sn_rgb, ray);
                }
            }
            // Jitter-aligned Blackman-Harris kernel weight in render-pixel coordinates.
            // Native TSR needs the neighborhood moments below, but only
            // upscaling consumes the spatial/depth weights and confidence.
            if (taau_on) {
                let q_pos = vec2<f32>(q) + 0.5 - jit_px;
                let delta = q_pos - scene_f;
                let w_bh = exp(-2.29 * dot(delta, delta));
                var dw = 1.0;
                if ((dn > 0.0) != (d > 0.0)) {
                    dw = 0.08;
                } else if (d > 0.0 && dn > 0.0) {
                    let rel_d = abs(dn - d) / max(max(dn, d), 1e-5);
                    dw = exp(-rel_d * 6.0);
                }
                let w_k = w_bh * dw / (1.0 + max(lk_luma(sn_rgb), 0.0));
                u_acc = u_acc + sn_rgb * w_k;
                u_w = u_w + w_k;
                w_center = max(w_center, w_bh * select(0.25, 1.0, dw > 0.5));
            }
            // The disc is added after reconstruction. Include it in the sky
            // samples used to clip history, just as in the TAA paths below.
            let s = rs_ycocg(rs_tm(sn_rgb + lit + select(vec3<f32>(0.0), lunar_opt + sun_opt, dn <= 0.0)));
// sf:TSR&STABLE_EDGES+
            if (native_aa) {
                let ij = vec2f(f32(ox), f32(oy));
                edge_direction += ij * s.x;
                coverage_delta += rs_coverage_weight(ij, jit_px) * (sn_rgb - center_scene);
// sf:TSR&MOTION_COVERAGE+
                motion_delta += rs_motion_weight(ij, jit_px) * (sn_rgb - center_scene);
                depth_gradient += ij * (dn - d);
                depth_moment += (dn - d) * (dn - d);
// sf:TSR&STABLE_EDGES+
            }
// sf:TSR+
            m1 = m1 + s;
            m2 = m2 + s * s;
            c_min = min(c_min, s);
            c_max = max(c_max, s);
            if (abs(ox) + abs(oy) <= 1) {
                c1 = c1 + s;
                c2 = c2 + s * s;
            }
        }
        var c_cur = c;
        if (taau_on && u_w > 1e-5) {
            c_cur = max(u_acc / u_w, vec3<f32>(0.0)) + chroma_delta + fullres_add;
            if (any(c_cur != c_cur)) {
                c_cur = c;
            }
        }
// sf:TSR&MOTION_COVERAGE+
        var room_pixel = false;
// sf:TSR&MOTION_COVERAGE&ROOM_AIR+
        // A fresh strip exposed by a pan has no previous sample. Resolve
        // its jittered footprint before either history rejection path.
        // ra:coverage room_pixel = native_aa && ra.count.x > .5;
        if (room_pixel) {
            c_cur = max(c_cur + coverage_delta, vec3f(0.));
        }
// sf:TSR+
        // Frame 0 / camera cut: reset confidence and lock cleanly to 0, output clean reconstructed frame.
        if (skyu.taa.y < 0.5) {
            *out_conf = vec2<f32>(0.0, 0.0);
// sf:TSR&MOTION_VECTORS+
            return rs_out(rs_vel_debug(max(c_cur, vec3<f32>(0.0)), p, dims), dist);
// sf:TSR&!MOTION_VECTORS+
            return rs_out(max(c_cur, vec3<f32>(0.0)), dist);
// sf:TSR+
        }
        let nearest_velocity = textureLoad(rs_vel, best_p, 0);
        let v = nearest_velocity.xy;
        let vc_vel = textureLoad(rs_vel, p, 0).xy;
        var reactive = 0.0;
// sf:TSR&MOTION_VECTORS+
        if ((u32(look.fog_color.w + 0.5) & 128u) != 0u && v.x > 1000.0) {
            let vr = select(v.x, vc_vel.x, vc_vel.x > 1000.0 && vc_vel.x < 60000.0);
            if (vr > 1000.0 && vr < 60000.0) {
                reactive = clamp((vr - 2000.0) * 0.001, 0.0, 1.0);
            }
        }
// sf:TSR+
        let hist_dims = vec2<f32>(out_dims);
        // Closest-depth world offset at `best_p` for camera-only screen velocity `cam_v`.
        var best_rel = rel;
        if (best_d > d && best_d > 0.0) {
            let buv = (vec2<f32>(best_p) + 0.5) / vec2<f32>(dims);
            let bndc = vec2<f32>(buv.x * 2.0 - 1.0, 1.0 - buv.y * 2.0);
            let bw = look.inv_view_proj * vec4<f32>(bndc, best_d, 1.0);
            best_rel = bw.xyz / bw.w;
            let bfwd = max(dot(normalize(best_rel), look.cam_fwd.xyz), 1e-3);
            let bfar = 1e-9 / best_d / bfwd;
            if (bfar > length(best_rel)) {
                best_rel = normalize(best_rel) * bfar;
            }
        }
        let cam_world = skyu.eye.xyz + best_rel;
        var prev_world = cam_world;
// sf:TSR&ESCALATORS+
        if (v.x > 1000.0) {
            prev_world = esc_prev_point(prev_world, skyu.wet.w, skyu.taa.w);
        }
// sf:TSR+
// sf:TSR+
        var pc = skyu.prev_vp * vec4f(prev_world, 1.);
        var cc = skyu.vp * vec4f(cam_world, 1.);
// sf:TSR&MOTION_COVERAGE+
        // Subtract the eyes before projection. With world coordinates in
        // kilometres, subtracting two clip positions loses subpixel motion
        // at nearby walls. Only x, y and w of these projections are used.
        if (native_aa) {
            let travel = (skyu.eye.xyz - skyu.prev_eye.xyz) + (prev_world - cam_world);
            pc = skyu.prev_vp * vec4f(best_rel + travel, 0.);
            cc = skyu.vp * vec4f(best_rel, 0.);
        }
// sf:TSR+
        let cam_proj_ok = pc.w > 1e-4 && cc.w > 1e-4;
        let pc_w = select(1.0, pc.w, abs(pc.w) > 1e-4);
        let cc_w = select(1.0, cc.w, abs(cc.w) > 1e-4);
        let puv = vec2<f32>(pc.x / pc_w * 0.5 + 0.5, 0.5 - pc.y / pc_w * 0.5);
        let cur_uv = vec2<f32>(cc.x / cc_w * 0.5 + 0.5, 0.5 - cc.y / cc_w * 0.5);
        let cam_v = cur_uv - puv;
        let re_rel = select(rel, best_rel, v.x > 1000.0);
        var prev_uv: vec2<f32>;
        var moving = 0.0;
        if (v.x > 1000.0) {
            prev_uv = select(vec2<f32>(-1.0), uv - cam_v, cam_proj_ok);
        } else {
            prev_uv = uv - v;
            // Measure object-relative screen motion (`v - cam_v`) so parked cars, calm trees,
            // and 3D grass blades moving only with the camera stay at `moving ~= 0`.
            let obj_v = select(v, v - cam_v, cam_proj_ok);
            moving = smoothstep(0.15, 0.75, length(obj_v * hist_dims));
        }
// sf:TSR&MOTION_COVERAGE&FOLIAGE_VEL+
        var leaf = 0.;
        if (native_aa && nearest_velocity.z > .5 && v.x < 1000. && cam_proj_ok) {
            let wind_px = length((v - cam_v) * hist_dims);
            let gap = select(0., length((vc_vel - v) * hist_dims), vc_vel.x < 1000.);
            let travel = skyu.eye.xyz - skyu.prev_eye.xyz;
            let spread = (best_d - d_min) / max(best_d, 1e-5);
            let parallax = length(travel) * hist_dims.y * spread / max(pc.w, 1e-4);
            leaf = rs_leaf_support(wind_px, parallax, smoothstep(.25, 1., gap), reactive);
            // The nearest leaf can change at each jitter phase. Its
            // subpixel sway must not advect the gaps and sky with it.
            prev_uv = mix(prev_uv, uv - cam_v, leaf);
            moving *= 1. - leaf;
        }
// sf:TSR&MOTION_COVERAGE+
        if (room_pixel && d > 0.) {
            let spread = (best_d - d_min) / max(best_d, 1e-5);
            crease = rs_crease_strength(depth_moment, depth_gradient, d, spread)
                * (1. - max(reactive, moving));
            // ra:coverage if (crease > 0. && dist > ra_reach(ray)) { crease = 0.; }
        }
// sf:TSR+
        if (any(prev_uv < vec2<f32>(0.0)) || any(prev_uv > vec2<f32>(1.0))) {
            *out_conf = vec2<f32>(0.0, 0.0);
// sf:TSR&MOTION_COVERAGE+
            // Fresh pixels at either side of a turn have no previous footprint.
            if (native_aa) {
                let edge = (best_d - d_min) / max(best_d, 1e-5);
                let footprint = mix(coverage_delta, motion_delta, smoothstep(.03, .25, edge));
                c_cur = rs_room_coverage(p, dims, d, depth_gradient, jit_px, vol, center_scene, c, footprint, crease);
            }
// sf:TSR&MOTION_VECTORS+
            return rs_out(rs_vel_debug(max(c_cur, vec3<f32>(0.0)), p, dims), dist);
// sf:TSR&!MOTION_VECTORS+
            return rs_out(max(c_cur, vec3<f32>(0.0)), dist);
// sf:TSR+
        }

        let speed = length((uv - prev_uv) * hist_dims);
        // Compare effective screen velocities at `best_p` and `p` using camera-only `cam_v` for VEL_NONE
        // pixels so parked cars/trees/grass bordering static asphalt or sky have `vel_disc ~= 0`.
        let eff_v = select(v, cam_v, v.x > 1000.0);
        let eff_vc = select(vc_vel, cam_v, vc_vel.x > 1000.0);
        let vel_disc = select(0.0, smoothstep(1.0, 4.0, length((eff_v - eff_vc) * hist_dims)), cam_proj_ok || (v.x <= 1000.0 && vc_vel.x <= 1000.0));

        // Rounded YCoCg moments (blend 9-tap box and 5-tap cross) + local high-frequency contrast.
        m1 = m1 / 9.0;
        let sig9 = sqrt(max(m2 / 9.0 - m1 * m1, vec3<f32>(0.0)));
        c1 = c1 / 5.0;
        let sig5 = sqrt(max(c2 / 5.0 - c1 * c1, vec3<f32>(0.0)));
        let mu = 0.5 * (m1 + c1);
        let sigma = 0.5 * (sig9 + sig5);
        let hf = smoothstep(0.035, 0.14, (c_max.x - c_min.x) / max(mu.x + 0.08, 0.08));

        // Previous frame's per-pixel temporal confidence (R) & thin-detail lock (G).
        let prev_cl = textureSampleLevel(rs_conf_prev, rs_lin, prev_uv, 0.0).rg;
        let prev_conf = prev_cl.r;
        // (`--history-uncover`, look.rs bit 8192) G at 1 says a mover (an agent's velocity) wrote
        // that history; a lock stays under it.
        let uncover_on = (u32(look.fog_color.w + 0.5) & 8192u) != 0u;
        let left_by_mover = uncover_on && prev_cl.g > 0.99;
        let prev_lock = select(prev_cl.g, 0.0, left_by_mover);

        // Purely geometric depth + velocity discontinuity disocclusion rejection (matching TAA_POLISH).
        let depth_edge = select(0.0, clamp((best_d - d_min) / max(best_d, 1e-5), 0.0, 1.0), best_d > 0.0);
        var geom_disocc = max(
            select(0.0, smoothstep(0.18, 0.55, depth_edge) * smoothstep(0.5, 3.0, speed), moving > 0.5),
            vel_disc * 0.75,
        );
        if (SF_CAMERA) {
            let hp = clamp(vec2<i32>(prev_uv * hist_dims), vec2<i32>(0), out_dims - 1);
            let ha = textureLoad(rs_hist, hp, 0).a;
            if (ha >= 2.0) {
                let prev_sky = ha > 60000.0;
                let cur_sky = dist < 0.0;
                if (prev_sky != cur_sky) {
                    geom_disocc = max(geom_disocc, smoothstep(0.35, 1.5, speed));
                } else if (!cur_sky) {
                    let prev_dist = ha - 2.0;
                    let exp_dist = length(skyu.eye.xyz + re_rel - skyu.prev_eye.xyz);
                    let rel_err = abs(prev_dist - exp_dist) / max(max(prev_dist, exp_dist), 2.0);
                    geom_disocc = max(geom_disocc, smoothstep(0.14, 0.35, rel_err) * smoothstep(0.25, 1.2, speed));
                }
            }
        }

// sf:TSR&MOTION_COVERAGE+
        // Velocity dilation follows the nearest layer. Do not carry
        // that layer onto the background when they move apart.
        if (native_aa && depth_edge > .02 && cam_proj_ok) {
            let translation = skyu.prev_vp * vec4f(skyu.eye.xyz - skyu.prev_eye.xyz, 0.);
            let gap = rs_parallax_px(pc, translation, depth_edge, hist_dims);
            geom_disocc = max(geom_disocc, smoothstep(.25, 1., gap));
        }
// sf:TSR+
        // A shoe or a door that left a still ground: the velocity here is the ground's, its depth
        // is right and, with the camera still, nothing else asks, so the old picture stayed for a
        // second. Dropped only where no mover is in the 3 x 3 (a standing car's edge keeps its own).
        // While one is, the mark stays, so a slow shoe's edge is dropped once it has gone.
        var near_mover = false;
        if (left_by_mover && v.x > 1000.0 && vc_vel.x > 1000.0) {
            for (var k = 0; k < 9; k = k + 1) {
                let q = clamp(p + vec2<i32>(k % 3 - 1, k / 3 - 1) * nb_step, vec2<i32>(0), dims - 1);
                near_mover = near_mover || textureLoad(rs_vel, q, 0).x <= 1000.0;
            }
            if (!near_mover) {
                geom_disocc = 1.0;
            }
        }

        // Sample 5-tap Catmull-Rom history (and glass reflection history when compiled in).
        var h_raw = rs_ycocg(rs_tm(rs_history(prev_uv)));
// sf:TSR&GLASS_REPROJECT+
        if (moving < 0.5) {
            h_raw = rs_glass_history(h_raw, rs_ycocg(rs_tm(c_cur)), prev_uv, rs_glass_prev_uv(p, uv, rel), hist_dims);
        }
// sf:TSR+
        // Normalized YCoCg divergence against current 3x3 neighborhood (used only to release thin-detail
        // lock and mildly cap confidence — never to slam temporal blend weight to 0.85 on jittered edges).
        let clamp_err = length((h_raw - mu) / max(sigma + vec3<f32>(0.025), vec3<f32>(0.025)));
        let color_disocc = smoothstep(2.6, 5.2, clamp_err) * smoothstep(0.35, 2.0, speed + moving * 2.0);

// sf:TSR&MOTION_COVERAGE&FOLIAGE_VEL+
        // A jittered ray can alternate between the canopy and its
        // background during a pan. A colour outside both layers still
        // invalidates the match, as does velocity disagreement.
        leaf *= 1. - max(vel_disc, color_disocc);
        geom_disocc = max(vel_disc * .75, geom_disocc * (1. - leaf));
// sf:TSR+
        // Effective thin-detail lock (active only on stable, non-disoccluded, non-reactive pixels).
        let still_w = (1.0 - smoothstep(0.15, 1.0, speed)) * (1.0 - max(moving, geom_disocc));
        let lock_eff = prev_lock * still_w * (1.0 - color_disocc) * (1.0 - smoothstep(0.05, 0.25, reactive));

        // Dynamic variance clipping box: thin-detail lock widens gamma smoothly up to <= 1.85;
        // genuine object motion, geometric disocclusion, and reactive masks tighten cleanly to prevent ghosting.
        let base_still = select(1.50, 1.65, SF_CAM_RESOLVE);
        let locked_still = min(mix(base_still, 1.85, lock_eff), 1.85);
        var gamma = mix(locked_still, 0.95, smoothstep(0.08, 1.2, speed));
        gamma = mix(gamma, 0.72, max(moving, geom_disocc));
// sf:TSR&MOTION_VECTORS+
        if (reactive > 0.0) {
            gamma = rs_reactive_gamma(gamma, reactive);
        }
// sf:TSR+
        var lo = mu - gamma * sigma;
        var hi = mu + gamma * sigma;
// sf:TSR&STABLE_EDGES+
        var edge_support = 0.;
// sf:TSR&MOTION_COVERAGE+
        var valid_pan = 0.;
// sf:TSR&STABLE_EDGES+
        if (native_aa) {
            // A moving subpixel edge can take any coverage between the two
            // visible surfaces. Preserve that range for validated history.
            var subtle = false;
// sf:TSR&STABLE_EDGES&EDGE_COVERAGE+
            subtle = true;
// sf:TSR&STABLE_EDGES+
            let support = rs_edge_support(edge_direction, c_min.x, c_max.x, max(max(reactive, moving), geom_disocc), subtle);
            edge_support = support * smoothstep(.30, .75, prev_conf) * (1. - color_disocc);
            lo = mix(lo, min(lo, c_min), support);
            hi = mix(hi, max(hi, c_max), support);
            if (subtle) {
                // Clipping scales all three YCoCg channels by the tightest
                // bound. Allow chroma uncertainty proportional to the local
                // luma range so a near-grey shadow keeps its subpixel history.
                let width = max(c_max.x - c_min.x, 0.);
                let faint = 1. - smoothstep(.22, .5, width / max(c_max.x, 1e-6));
                let pad = width * support * faint * vec3f(.25, .30, .30);
                lo -= pad;
                hi += pad;
            }
// sf:TSR&MOTION_COVERAGE+
            // In a pan, the same patch can alternate between a step and
            // a flat footprint. Keep reconstructing across that transition.
            // Hard disocclusions and animated surfaces retain normal rejection.
            let pan = smoothstep(.08, 1., speed);
            let valid = 1. - max(max(reactive, moving), max(color_disocc, geom_disocc));
            let quiet = 1. - smoothstep(.20, .50, (c_max.x - c_min.x) / max(c_max.x, 1e-6));
            valid_pan = pan * valid * quiet * (1. - smoothstep(.04, .15, depth_edge));
// sf:TSR&MOTION_COVERAGE&FOLIAGE_VEL+
            valid_pan = max(valid_pan, leaf * valid);
            lo = mix(lo, min(lo, c_min), leaf);
            hi = mix(hi, max(hi, c_max), leaf);
// sf:TSR&MOTION_COVERAGE+
            // A narrow high-contrast line can lose a whole sample
            // even when the layer behind it is at a similar depth.
            // Widen the current footprint during motion in either case.
            let split = max(geom_disocc, moving) * smoothstep(.03, .25, depth_edge);
            let spatial = max(split, hf) * pan;
            if (room_pixel) {
                let footprint = mix(coverage_delta, motion_delta, spatial);
                crease *= pan;
                c_cur = rs_room_coverage(p, dims, d, depth_gradient, jit_px, vol, center_scene, c, footprint, crease);
                // Thin features can have opposing gradients inside one
                // footprint. Geometry, motion and colour still veto reuse.
                valid_pan = valid;
                lo = mix(lo, min(lo, c_min), valid);
                hi = mix(hi, max(hi, c_max), valid);
            } else {
                c_cur = max(c_cur + mix(coverage_delta * max(support, valid_pan), motion_delta, spatial), vec3f(0.));
            }
            let history = valid_pan * smoothstep(.25, .75, prev_conf);
            edge_support = max(edge_support, history);
            // The box can collapse to zero on smooth paint when the
            // current footprint misses the edge. Allow a small fraction
            // of local luminance for indirect-light sampling noise.
            let floor_width = mu.x * vec3f(.04, .02, .02) * history;
            lo = min(lo, mu - floor_width);
            hi = max(hi, mu + floor_width);
// sf:TSR&STABLE_EDGES&!MOTION_COVERAGE+
            c_cur = max(c_cur + coverage_delta * support, vec3f(0.));
// sf:TSR&STABLE_EDGES+
        }
// sf:TSR+

        let ctr = 0.5 * (lo + hi);
        let ext = max(0.5 * (hi - lo), vec3<f32>(1e-5));
        let off = h_raw - ctr;
        let ts = abs(off / ext);
        let mx = max(ts.x, max(ts.y, ts.z));
        var h = h_raw;
        if (mx > 1.0) {
            h = ctr + off / mx;
        }
// sf:TSR&MOTION_COVERAGE+
        // A chroma outlier cannot drag otherwise valid luma to the
        // centre of the current box. Stay inside all three bounds.
        h = mix(h, clamp(h_raw, lo, hi), valid_pan);
        var room_reuse = 0.;
        if (room_pixel) {
            room_reuse = rs_room_history(h_raw.x, c_min.x, c_max.x, speed, prev_conf, valid_pan);
            // With a stationary view, an edge can alternate between two
            // unrelated depths. Trust the matched layer for that phase.
            let boundary = max(smoothstep(.05, .25, depth_edge), prev_lock);
            let fixed = 1. - smoothstep(.1, .6, max(speed, length(cam_v * hist_dims)));
            let safe = 1. - smoothstep(.05, .3, max(moving, reactive));
            room_reuse = max(room_reuse, boundary * fixed * safe * smoothstep(.2, .6, prev_conf));
            h = mix(h, rs_room_sample(h_raw, c_min, c_max, speed), room_reuse);
        }
// sf:TSR+
        let clip_disocc = smoothstep(1.35, 3.0, mx) * smoothstep(0.25, 1.5, speed + moving * 1.5);
        let color_shift = max(color_disocc, clip_disocc * 0.75);

        // Per-pixel History Confidence (R: normalized accumulated samples 0..1) and Thin-Detail Lock (G: 0..1).
        // Gentle motion decay retains ~6-10 effective samples during smooth camera walks while geometric
        // disocclusion resets cleanly to 0; quadratic reactive decay preserves grazing water stability.
        let motion_decay = mix(1.0, 0.90, smoothstep(1.0, 18.0, speed));
        let valid_decay = motion_decay * (1.0 - geom_disocc) * (1.0 - reactive * reactive * 0.75) * (1.0 - moving * 0.25);
        let sample_w = select(1.0, clamp(w_center, 0.15, 1.0), taau_on);
        let eff_prev_conf = min(prev_conf * valid_decay, mix(1.0, 0.55, color_shift));
        let new_conf = clamp(eff_prev_conf + sample_w / 10.0, 0.0, 1.0);

        let lock_break = max(geom_disocc, color_shift);
        let can_lock = still_w * hf * (1.0 - smoothstep(0.05, 0.25, reactive)) * (1.0 - smoothstep(0.15, 0.5, lock_break));
        let new_lock = select(0.0, clamp(prev_lock * 0.92 + 0.18 * can_lock, 0.0, 1.0), can_lock > 0.15);
        let mover_mark = select(min(new_lock, 0.98), 1.0, vc_vel.x <= 1000.0 || near_mover);
        *out_conf = vec2<f32>(new_conf, select(new_lock, mover_mark, uncover_on));

        // Confidence- and lock-driven blend weight.
        let cur = rs_ycocg(rs_tm(c_cur));
        let eff_samples = eff_prev_conf * 10.0;
        let conf_a = sample_w / max(eff_samples + sample_w, 1e-4);
        let warmup_w = 1.0 - smoothstep(0.35, 0.85, eff_prev_conf);
        var a = mix(0.06, 0.35, clamp(speed / 35.0, 0.0, 1.0) * 0.55 + moving * 0.20);
        a = a * mix(1.0, 0.65, lock_eff);
        if (taau_on) {
            a = a * mix(0.35, 1.0, clamp(w_center, 0.0, 1.0));
        }
        a = max(a, min(conf_a, 0.85) * warmup_w);
// sf:TSR&MOTION_VECTORS+
        // Preserve 627fd1673 Bay water specular firefly damping (`rs_reactive_alpha` before `anti_flicker`).
        if (reactive > 0.0) {
            a = rs_reactive_alpha(a, 0.06, 0.45, reactive, cur.x, m1.x, sig9.x);
        }
// sf:TSR+
        let luma_diff = abs(cur.x - h.x) / max(max(cur.x, h.x), 0.05);
        let anti_flicker = mix(1.0, 1.0 / (1.0 + 0.65 * luma_diff), still_w);
        a = a * anti_flicker;
// sf:TSR&STABLE_EDGES+
        // Cover a full native jitter cycle on stable edges. Keep history
        // warmup, disocclusion and the reactive mask authoritative.
        a = mix(a, min(a, 1. / 16.), edge_support);
// sf:TSR&MOTION_COVERAGE+
        // Average several jitter cycles only at rest. Keep normal
        // warmup, disocclusion and motion response during a pan.
        let settled = room_reuse * (1. - smoothstep(.1, 1., speed));
        a = mix(a, min(a, 1. / 32.), settled);
        // At a moving crease let the integrated frame outweigh the old phase.
        a = max(a, crease * .55);
// sf:TSR&MOTION_COVERAGE&FOLIAGE_VEL+
        let quiet_leaf = leaf * smoothstep(.3, .8, prev_conf) * (1. - smoothstep(.1, 1., speed));
        a = mix(a, min(a, .02), quiet_leaf);
// sf:TSR+
        a = mix(a, 0.85, geom_disocc);
        a = max(a, 1.0 / (skyu.taa.y + 1.0));
        a = clamp(a, 0.02, 1.0);

        let outc = rs_itm(rs_rgb(mix(h, cur, a)));
// sf:TSR&MOTION_VECTORS+
        return rs_out(rs_vel_debug(max(outc, vec3<f32>(0.0)), p, dims), dist);
// sf:TSR&!MOTION_VECTORS+
        return rs_out(max(outc, vec3<f32>(0.0)), dist);
// sf:TSR+
    }
// sf:end
// sf:MOTION_VECTORS+
    if (skyu.taa.x < 0.5 || skyu.taa.y < 0.5) {
        return rs_out(rs_vel_debug(c, p, dims), dist);
    }
// sf:MOTION_VECTORS-
    if (skyu.taa.x < 0.5 || skyu.taa.y < 0.5) {
        return rs_out(c, dist);
    }
// sf:end
// sf:TAA_POLISH+
    let taa_polish_on = (u32(look.fog_color.w + 0.5) & 1u) != 0u;
    if (taa_polish_on) {
        // Unified 3x3 pass: closest-depth velocity dilation + 9-tap box & 5-tap cross YCoCg moments.
        var best_p = p;
        var best_d = d;
        var d_min = d;
        var m1 = vec3<f32>(0.0);
        var m2 = vec3<f32>(0.0);
        var c1 = vec3<f32>(0.0);
        var c2 = vec3<f32>(0.0);
        let nb_step_p = select(vec2<i32>(1), max(vec2<i32>(1), vec2<i32>(round(vec2<f32>(dims) / vec2<f32>(out_dims)))), ssaa_on);
        for (var k = 0; k < 9; k = k + 1) {
            let ox = k % 3 - 1;
            let oy = k / 3 - 1;
            let q = clamp(p + vec2<i32>(ox, oy) * nb_step_p, vec2<i32>(0), dims - 1);
            var dn = d;
            var sn_rgb = center_scene;
            if (k != 4) {
                dn = textureLoad(rs_depth, q, 0);
                if (dn > best_d) {
                    best_d = dn;
                    best_p = q;
                }
                d_min = min(d_min, dn);
                var vn = vol;
                if (skyu.flags.w == 1u && (dn > 0.0) != (d > 0.0)) {
                    let d_n = select(-1.0, dist, dn > 0.0);
                    let uv_n = (vec2<f32>(q) + 0.5) / vec2<f32>(dims);
                    vn = rs_aaa_vol(rs_volume(uv_n, d_n, ray), uv_n, d_n, ray, dn, sea_t);
                    vn = rs_photo_golden_vol(vn, d_n, ray, dn, sea_t);
                }
                sn_rgb = rs_scene(q, dims, vn);
                if (SF_PHOTO_TONEMAP && dn <= 0.0 && sea_t >= 1e8) {
                    sn_rgb = rs_photo_sky(sn_rgb, ray);
                }
            }
            let s = rs_ycocg(rs_tm(sn_rgb + lit + select(vec3<f32>(0.0), lunar_opt + sun_opt, dn <= 0.0)));
            m1 = m1 + s;
            m2 = m2 + s * s;
            if (abs(ox) + abs(oy) <= 1) {
                c1 = c1 + s;
                c2 = c2 + s * s;
            }
        }
        let v = textureLoad(rs_vel, best_p, 0).xy;
// sf:TAA_POLISH&MOTION_VECTORS+
        var reactive = 0.0;
        if ((u32(look.fog_color.w + 0.5) & 128u) != 0u && v.x > 1000.0) {
            let vc = textureLoad(rs_vel, p, 0).xy;
            let vr = select(v.x, vc.x, vc.x > 1000.0 && vc.x < 60000.0);
            if (vr > 1000.0 && vr < 60000.0) {
                reactive = clamp((vr - 2000.0) * 0.001, 0.0, 1.0);
            }
        }
// sf:TAA_POLISH+
        var prev_uv: vec2<f32>;
        var moving = 0.0;
        var re_rel = rel;
        if (v.x > 1000.0) {
            if (best_d > d && best_d > 0.0) {
                let buv = (vec2<f32>(best_p) + 0.5) / vec2<f32>(dims);
                let bndc = vec2<f32>(buv.x * 2.0 - 1.0, 1.0 - buv.y * 2.0);
                let bw = look.inv_view_proj * vec4<f32>(bndc, best_d, 1.0);
                re_rel = bw.xyz / bw.w;
                let bfwd = max(dot(normalize(re_rel), look.cam_fwd.xyz), 1e-3);
                let bfar = 1e-9 / best_d / bfwd;
                if (bfar > length(re_rel)) {
                    re_rel = normalize(re_rel) * bfar;
                }
            }
            // Always jitter-compensated camera reprojection so static high/hyper frames never blur.
            var prev_world = skyu.eye.xyz + re_rel;
// sf:TAA_POLISH&ESCALATORS+
            // (`--subway`) a running escalator's step was a frame's run back along its belt
            prev_world = esc_prev_point(prev_world, skyu.wet.w, skyu.taa.w);
// sf:TAA_POLISH+
            let pc = skyu.prev_vp * vec4<f32>(prev_world, 1.0);
            let puv = vec2<f32>(pc.x / pc.w * 0.5 + 0.5, 0.5 - pc.y / pc.w * 0.5);
            let cc = skyu.vp * vec4<f32>(skyu.eye.xyz + re_rel, 1.0);
            let cur_uv = vec2<f32>(cc.x / cc.w * 0.5 + 0.5, 0.5 - cc.y / cc.w * 0.5);
            prev_uv = uv + (puv - cur_uv);
        } else {
            prev_uv = uv - v;
// sf:TAA_POLISH&MOTION_VECTORS+
            moving = smoothstep(0.05, 0.45, length(v * vec2<f32>(out_dims)));
// sf:TAA_POLISH&!MOTION_VECTORS+
            moving = 1.0;
// sf:TAA_POLISH&FOLIAGE_VEL+
            // Wind motion already maps to the same leaf in the previous frame.
            if (textureLoad(rs_vel, best_p, 0).z > 0.5) { moving = 0.0; }
// sf:TAA_POLISH+
        }
// sf:TAA_POLISH&MOTION_VECTORS+
        if (any(prev_uv < vec2<f32>(0.0)) || any(prev_uv > vec2<f32>(1.0))) {
            return rs_out(rs_vel_debug(c, p, dims), dist);
        }
// sf:TAA_POLISH&!MOTION_VECTORS+
        if (any(prev_uv < vec2<f32>(0.0)) || any(prev_uv > vec2<f32>(1.0))) {
            return rs_out(c, dist);
        }
// sf:TAA_POLISH+
        // Rounded YCoCg variance clipping: blend 9-tap box and 5-tap cross moments.
        m1 = m1 / 9.0;
        let sig9 = sqrt(max(m2 / 9.0 - m1 * m1, vec3<f32>(0.0)));
        c1 = c1 / 5.0;
        let sig5 = sqrt(max(c2 / 5.0 - c1 * c1, vec3<f32>(0.0)));
        let mu = 0.5 * (m1 + c1);
        let sigma = 0.5 * (sig9 + sig5);

        let hist_dims = vec2<f32>(out_dims);
        let speed = length((uv - prev_uv) * hist_dims);
        // Depth disocclusion rejection (nearest previous distance under SF_CAMERA + moving edge guard).
        let depth_edge = select(0.0, clamp((best_d - d_min) / max(best_d, 1e-5), 0.0, 1.0), best_d > 0.0);
        var disocc = select(0.0, smoothstep(0.18, 0.55, depth_edge) * smoothstep(0.5, 3.0, speed), moving > 0.5);
        if (SF_CAMERA) {
            let hp = clamp(vec2<i32>(prev_uv * hist_dims), vec2<i32>(0), out_dims - 1);
            let ha = textureLoad(rs_hist, hp, 0).a;
            if (ha >= 2.0) {
                let prev_sky = ha > 60000.0;
                let cur_sky = dist < 0.0;
                if (prev_sky != cur_sky) {
                    disocc = max(disocc, smoothstep(0.35, 1.5, speed));
                } else if (!cur_sky) {
                    let prev_dist = ha - 2.0;
                    let exp_dist = length(skyu.eye.xyz + re_rel - skyu.prev_eye.xyz);
                    let rel_err = abs(prev_dist - exp_dist) / max(max(prev_dist, exp_dist), 2.0);
                    disocc = max(disocc, smoothstep(0.14, 0.35, rel_err) * smoothstep(0.25, 1.2, speed));
                }
            }
        }

        // Dynamic variance box: wide when still (converges thin curbs/windows/wires), tight in motion.
        let still_gamma = select(1.85, CAM_RESOLVE_GAMMA, SF_CAM_RESOLVE);
        var gamma = mix(still_gamma, 0.95, smoothstep(0.08, 1.2, speed));
        gamma = mix(gamma, 0.72, max(moving, disocc));
// sf:TAA_POLISH&MOTION_VECTORS+
        if (reactive > 0.0) {
            gamma = rs_reactive_gamma(gamma, reactive);
        }
// sf:TAA_POLISH+
        let lo = mu - gamma * sigma;
        let hi = mu + gamma * sigma;

        var h = rs_ycocg(rs_tm(rs_history(prev_uv)));
// sf:end
// sf:TAA_POLISH&GLASS_REPROJECT+
        if (moving < 0.5) {
            h = rs_glass_history(h, rs_ycocg(rs_tm(c)), prev_uv, rs_glass_prev_uv(p, uv, rel), hist_dims);
        }
// sf:end
// sf:TAA_POLISH+
        let ctr = 0.5 * (lo + hi);
        let ext = max(0.5 * (hi - lo), vec3<f32>(1e-5));
        let off = h - ctr;
        let ts = abs(off / ext);
        let mx = max(ts.x, max(ts.y, ts.z));
        if (mx > 1.0) {
            h = ctr + off / mx;
        }
        let cur = rs_ycocg(rs_tm(c));
        // Anti-flicker luminance stability on near-static sub-pixel highlights without blurring motion.
        let luma_diff = abs(cur.x - h.x) / max(max(cur.x, h.x), 0.05);
        let still_w = (1.0 - smoothstep(0.15, 1.0, speed)) * (1.0 - max(moving, disocc));
        let anti_flicker = mix(1.0, 1.0 / (1.0 + 0.65 * luma_diff), still_w);
        var a = mix(0.06, 0.35, clamp(speed / 35.0, 0.0, 1.0) * 0.55 + moving * 0.20);
// sf:TAA_POLISH&MOTION_VECTORS+
        if (reactive > 0.0) {
            a = rs_reactive_alpha(a, 0.06, 0.45, reactive, cur.x, m1.x, sig9.x);
        }
// sf:TAA_POLISH+
        a = a * anti_flicker;
        a = mix(a, 0.85, disocc);
        a = max(a, 1.0 / (skyu.taa.y + 1.0));
        if (taau_on) {
            a = mix(a * mix(0.55, 1.0, taau_conf), a, disocc);
        }
        let outc = rs_itm(rs_rgb(mix(h, cur, a)));
// sf:TAA_POLISH&MOTION_VECTORS+
        return rs_out(rs_vel_debug(max(outc, vec3<f32>(0.0)), p, dims), dist);
// sf:TAA_POLISH&!MOTION_VECTORS+
        return rs_out(max(outc, vec3<f32>(0.0)), dist);
// sf:TAA_POLISH+
    }
// sf:end
    // Where this pixel was last frame.
    var vel_p = p;
    var vel_d = d;
    var re_rel_fb = rel;
// sf:TAAU|DRS|SSAA+
    // Fix legacy `--taau` / `--ssaa` without `--taa-polish`: apply 3x3 closest-depth velocity dilation.
    if (taau_on || ssaa_on) {
        let nb_step_v = select(vec2<i32>(1), max(vec2<i32>(1), vec2<i32>(round(vec2<f32>(dims) / vec2<f32>(out_dims)))), ssaa_on);
        for (var k = 0; k < 9; k = k + 1) {
            if (k == 4) { continue; } // vel_d starts at the centre depth.
            let q = clamp(p + vec2<i32>(k % 3 - 1, k / 3 - 1) * nb_step_v, vec2<i32>(0), dims - 1);
            let dn = textureLoad(rs_depth, q, 0);
            if (dn > vel_d) {
                vel_d = dn;
                vel_p = q;
            }
        }
        if (vel_d > d && vel_d > 0.0) {
            let buv = (vec2<f32>(vel_p) + 0.5) / vec2<f32>(dims);
            let bndc = vec2<f32>(buv.x * 2.0 - 1.0, 1.0 - buv.y * 2.0);
            let bw = look.inv_view_proj * vec4<f32>(bndc, vel_d, 1.0);
            re_rel_fb = bw.xyz / bw.w;
            let bfwd = max(dot(normalize(re_rel_fb), look.cam_fwd.xyz), 1e-3);
            let bfar = 1e-9 / vel_d / bfwd;
            if (bfar > length(re_rel_fb)) {
                re_rel_fb = normalize(re_rel_fb) * bfar;
            }
        }
    }
// sf:end
    let v = textureLoad(rs_vel, vel_p, 0).xy;
// sf:MOTION_VECTORS+
    var reactive = 0.0;
    if ((u32(look.fog_color.w + 0.5) & 128u) != 0u && v.x > 1000.0 && v.x < 60000.0) {
        reactive = clamp((v.x - 2000.0) * 0.001, 0.0, 1.0);
    }
// sf:end
    var prev_uv: vec2<f32>;
    var moving = 0.0;
    if (v.x > 1000.0) {
        var prev_world = skyu.eye.xyz + re_rel_fb;
// sf:ESCALATORS+
        // (`--subway`) a running escalator's step was a frame's run back along its belt
        prev_world = esc_prev_point(prev_world, skyu.wet.w, skyu.taa.w);
// sf:end
        let pc = skyu.prev_vp * vec4<f32>(prev_world, 1.0);
        prev_uv = vec2<f32>(pc.x / pc.w * 0.5 + 0.5, 0.5 - pc.y / pc.w * 0.5);
        var comp_jitter = SF_CAM_RESOLVE;
// sf:TAAU|DRS|SSAA+
        comp_jitter = comp_jitter || taau_on || ssaa_on;
// sf:end
        if (comp_jitter) {
            // (`--camera-resolve` / `--taau`) the camera's motion of the point alone, without this frame's
            // jitter: `rel` is the point the jittered pixel shows, and `prev_vp` (unjittered)
            // puts it half a pixel or so off the pixel even when nothing moved; read there, the
            // history was resampled at a random sub-pixel offset every frame and blurred. The
            // agents' velocity below is unjittered at both ends already.
            let cc = skyu.vp * vec4<f32>(skyu.eye.xyz + re_rel_fb, 1.0);
            let cur_uv = vec2<f32>(cc.x / cc.w * 0.5 + 0.5, 0.5 - cc.y / cc.w * 0.5);
            prev_uv = uv + (prev_uv - cur_uv);
        }
    } else {
        prev_uv = uv - v;
// sf:MOTION_VECTORS+
        moving = smoothstep(0.05, 0.45, length(v * vec2<f32>(out_dims)));
// sf:MOTION_VECTORS-
        moving = 1.0;
// sf:FOLIAGE_VEL+
        // Wind motion already maps to the same leaf in the previous frame.
        if (textureLoad(rs_vel, vel_p, 0).z > 0.5) { moving = 0.0; }
// sf:end
    }
// sf:MOTION_VECTORS+
    if (any(prev_uv < vec2<f32>(0.0)) || any(prev_uv > vec2<f32>(1.0))) {
        return rs_out(rs_vel_debug(c, p, dims), dist);
    }
// sf:MOTION_VECTORS-
    if (any(prev_uv < vec2<f32>(0.0)) || any(prev_uv > vec2<f32>(1.0))) {
        return rs_out(c, dist);
    }
// sf:end
    // Neighbourhood moments (YCoCg, range-compressed).
    var m1 = vec3<f32>(0.0);
    var m2 = vec3<f32>(0.0);
    for (var k = 0; k < 9; k = k + 1) {
        var o = vec2<i32>(k % 3 - 1, k / 3 - 1);
// sf:SSAA+
        if (ssaa_on) {
            o = o * max(vec2<i32>(1), vec2<i32>(round(vec2<f32>(dims) / vec2<f32>(out_dims))));
        }
// sf:end
        // a neighbour on the other side of a sky / geometry edge takes its
        // own volume (with the atmosphere tables a sky pixel's colour is the
        // volume's, not the scene's dome): the clipping box made with the centre's
        // volume let the old dome's blue into the history round every tree and roof.
        var dn_sky = d <= 0.0;
        var sn_rgb = center_scene;
        if (k != 4) {
            var vn = vol;
            if (skyu.flags.w == 1u) {
                let dn = textureLoad(rs_depth, clamp(p + o, vec2<i32>(0), dims - 1), 0);
                dn_sky = dn <= 0.0;
                if ((dn > 0.0) != (d > 0.0)) {
                    let d_n = select(-1.0, dist, dn > 0.0);
                    let uv_n = (vec2<f32>(p + o) + 0.5) / vec2<f32>(dims);
                    vn = rs_aaa_vol(rs_volume(uv_n, d_n, ray), uv_n, d_n, ray, dn, sea_t);
                    vn = rs_photo_golden_vol(vn, d_n, ray, dn, sea_t);
                }
            }
            sn_rgb = rs_scene(p + o, dims, vn);
            if (SF_PHOTO_TONEMAP && dn_sky && sea_t >= 1e8) {
                sn_rgb = rs_photo_sky(sn_rgb, ray);
            }
        }
        let s = rs_ycocg(rs_tm(sn_rgb + lit + select(vec3<f32>(0.0), lunar_opt + sun_opt, dn_sky)));
        m1 = m1 + s;
        m2 = m2 + s * s;
    }
    m1 = m1 / 9.0;
    let sigma = sqrt(max(m2 / 9.0 - m1 * m1, vec3<f32>(0.0)));
    // the pixel's motion across the screen (px; with `--camera-resolve` / `--taau` the jitter is not motion).
    let speed = length((uv - prev_uv) * vec2<f32>(out_dims));
    var gamma = mix(1.25, 0.75, moving);
    if (SF_CAM_RESOLVE) {
        // (`--camera-resolve`) a still pixel's box widened: an edge, a wire or a frond's tip
        // thinner than a pixel is in this frame's sample or not as the jitter moves, and a box
        // from this frame alone clipped the history back to whichever side the sample fell
        // on (a stair-stepped edge); past half a pixel of motion the box is the model's again.
        gamma = mix(mix(CAM_RESOLVE_GAMMA, 1.25, smoothstep(0.05, 0.5, speed)), 0.75, moving);
    }
// sf:MOTION_VECTORS+
    if (reactive > 0.0) {
        gamma = rs_reactive_gamma(gamma, reactive);
    }
// sf:end
    let lo = m1 - gamma * sigma;
    let hi = m1 + gamma * sigma;
    var h = rs_ycocg(rs_tm(rs_history(prev_uv)));
// sf:GLASS_REPROJECT+
    if (moving < 0.5) {
        h = rs_glass_history(h, rs_ycocg(rs_tm(c)), prev_uv, rs_glass_prev_uv(p, uv, rel), vec2<f32>(textureDimensions(rs_hist)));
    }
// sf:end
    // Clip toward the neighbourhood mean (variance clipping, Salvi 2016).
    let ctr = 0.5 * (lo + hi);
    let ext = max(0.5 * (hi - lo), vec3<f32>(1e-5));
    let off = h - ctr;
    let ts = abs(off / ext);
    let mx = max(ts.x, max(ts.y, ts.z));
    if (mx > 1.0) {
        h = ctr + off / mx;
    }
    let cur = rs_ycocg(rs_tm(c));
    // More of the new frame while the pixel moves fast across the screen.
    var a = mix(skyu.taa.z, 0.35, clamp(speed / 40.0, 0.0, 1.0) * 0.5 + moving * 0.15);
// sf:MOTION_VECTORS+
    if (reactive > 0.0) {
        let luma_diff = abs(cur.x - h.x) / max(max(cur.x, h.x), 0.05);
        let still_w = (1.0 - smoothstep(0.15, 1.0, speed)) * (1.0 - moving);
        let anti_flicker = mix(1.0, 1.0 / (1.0 + 0.65 * luma_diff), still_w);
        a = rs_reactive_alpha(a, skyu.taa.z, 0.42, reactive, cur.x, m1.x, sigma.x) * anti_flicker;
    }
// sf:end
    if (SF_CAM_RESOLVE) {
        // (`--camera-resolve`) the first frames after a cut averaged evenly (frame n weighs
        // 1 / (n + 1)) until the steady weight takes over: the first, unresolved frame no
        // longer stands for a tenth of the picture twenty frames on.
        a = max(a, 1.0 / (skyu.taa.y + 1.0));
    }
// sf:TAAU|DRS+
    if (taau_on) {
        a = a * mix(0.55, 1.0, taau_conf);
        a = max(a, 1.0 / (skyu.taa.y + 1.0));
    }
// sf:end
    let outc = rs_itm(rs_rgb(mix(h, cur, a)));
// sf:MOTION_VECTORS+
    return rs_out(rs_vel_debug(max(outc, vec3<f32>(0.0)), p, dims), dist);
// sf:MOTION_VECTORS-
    return rs_out(max(outc, vec3<f32>(0.0)), dist);
// sf:end
}

@fragment
fn resolve_fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    var conf = vec2<f32>(0.0, 0.0);
    return rs_resolve_impl(pos, &conf, false);
}
// sf:TSR+

struct ResolveOut {
    @location(0) color: vec4<f32>,
    @location(1) conf: vec4<f32>,
};

@fragment
fn resolve_fs_tsr(@builtin(position) pos: vec4<f32>) -> ResolveOut {
    var conf = vec2<f32>(0.0, 0.0);
    let color = rs_resolve_impl(pos, &conf, false);
    return ResolveOut(color, vec4<f32>(conf, 0.0, 1.0));
}

struct ResolveOutPost {
    @location(0) color: vec4<f32>,
    @location(1) conf: vec4<f32>,
    @location(2) post: vec4<f32>,
};

/// (`needs_post_hdr`) the history and the non-history post target in one pass.
@fragment
fn resolve_fs_tsr_post(@builtin(position) pos: vec4<f32>) -> ResolveOutPost {
    var conf = vec2<f32>(0.0, 0.0);
    let color = rs_resolve_impl(pos, &conf, false);
    return ResolveOutPost(color, vec4<f32>(conf, 0.0, 1.0), color);
}
// sf:end

struct ResolvePost {
    @location(0) color: vec4<f32>,
    @location(1) post: vec4<f32>,
};

/// (`needs_post_hdr`) the history and the non-history post target in one pass.
@fragment
fn resolve_fs_post(@builtin(position) pos: vec4<f32>) -> ResolvePost {
    var conf = vec2<f32>(0.0, 0.0);
    let color = rs_resolve_impl(pos, &conf, false);
    return ResolvePost(color, color);
}
// sf:METALFX|TSR|TAA_POLISH+

@fragment
fn resolve_fs_pre_aa(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    var conf = vec2<f32>(0.0, 0.0);
    return rs_resolve_impl(pos, &conf, true);
}
// sf:end
