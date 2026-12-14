// (`--adapt-glare`, `SF_CAM_ADAPT_GLARE`; adapt_glare.rs)
// Physically grounded transient dark-to-light eye-adaptation glare executed strictly
// post-TAA and pre-tonemap in exposed scene-linear HDR (`hyper_tonemap.wgsl` and
// `look_cine_camera.wgsl`). Composed only when `CAM_BIT_ADAPT_GLARE` is compiled in;
// a zero-cost stub stands in when off (`0.000 ms`).

/// Point-source tear-meniscus horizontal streak + shimmering 6+12-ray ciliary corona
/// starburst over `cam_stars` (streetlamps, oncoming headlights, bright specular glints).
fn cam_adapt_glare_stars(pos: vec2<f32>, dims: vec2<f32>, eff_b: f32) -> vec3<f32> {
    let n = min(cam_stars.count, CAM_FLARE_SOURCES);
    if (n == 0u || !(eff_b > 0.0)) {
        return vec3<f32>(0.0);
    }
    let burst_streak = pow(max(eff_b, 1e-6), 1.15);
    let burst_star = pow(max(eff_b, 1e-6), 1.45);
    let px = max(dims.y / 1080.0, 1e-4);
    let ph = cam_state.glare_phase;
    let anam_k = select(1.0, 0.70, SF_CAM_ANAMORPHIC);
    let r0 = GLARE_STAR_FALLOFF.x;
    let p = GLARE_STAR_FALLOFF.y;
    let disp_corona = vec3<f32>(1.08, 1.00, 0.90);
    var acc = vec3<f32>(0.0);
    for (var i = 0u; i < n; i = i + 1u) {
        let a = cam_stars.s[2u * i];
        let d_px = pos - a.xy;
        let d = d_px / px;
        let along = abs(d.x);
        let across = abs(d.y);
        let len_1080 = clamp(a.w / px * GLARE_STAR_LEN_SCALE, GLARE_STAR_LEN_PX.x, GLARE_STAR_LEN_PX.y)
            * (0.35 + 0.65 * burst_streak);
        let star_rad = clamp(a.w / px * GLARE_CORONA_RAD_SCALE, GLARE_CORONA_RAD_PX.x, GLARE_CORONA_RAD_PX.y)
            * (0.30 + 0.70 * burst_star);
        let max_y = max(28.0, star_rad);
        if (along > max(len_1080, star_rad) || across > max_y) {
            continue;
        }
        let src = max(cam_stars.s[2u * i + 1u].rgb, vec3<f32>(0.0));
        let seed = fract(dot(a.xy, vec2<f32>(0.0173, 0.0291))) * 6.2831853 + f32(i) * 1.13;
        let blink_mod = sin(ph * 2.3 + seed) * sin(ph * 3.7 + seed * 0.6);

        // 1. Velvety tear-meniscus horizontal streak ribbon
        if (along <= len_1080 && across <= 28.0) {
            let w = GLARE_STAR_WIDTH.x + GLARE_STAR_WIDTH.y * along;
            let w_veil = w * GLARE_STAR_VEIL.x;
            let vw = GLARE_STAR_VEIL.y;
            let v_prof = (1.0 - vw) * exp(-(across * across) / (w * w)) / w
                + vw * exp(-(across * across) / (w_veil * w_veil)) / w_veil;
            let taper = 1.0 - smoothstep(0.30, 1.0, along / max(len_1080, 1.0));
            let rv = vec3<f32>(along) / GLARE_DISPERSION;
            let fall = pow(vec3<f32>(r0) / (vec3<f32>(r0) + rv), vec3<f32>(p)) / GLARE_DISPERSION;
            let mx = max(src.r, max(src.g, src.b));
            let mn = min(src.r, min(src.g, src.b));
            let sat = (mx - mn) / max(mx, 1e-5);
            let tail_t = smoothstep(0.10, 0.68, along / max(len_1080, 1.0));
            let tint_w = GLARE_TINT_MIX * tail_t * (1.0 - 0.55 * sat);
            let tint = mix(src, GLARE_TINT, tint_w);
            let shimmer = 0.84 + 0.16 * blink_mod;
            acc = acc + tint * fall * (a.z * GLARE_STAR_STREAK_GAIN * anam_k * burst_streak * v_prof * taper * shimmer);
        }

        // 2. Shimmering 6+12-ray ciliary corona starburst (exact integer powers, Metal MSL 2.4 clean)
        let r2 = dot(d, d);
        if (r2 <= star_rad * star_rad) {
            let r = sqrt(r2);
            let ang = atan2(d.y, d.x);
            let c6 = abs(cos(3.0 * (ang + seed * 0.11)));
            let c6_2 = c6 * c6;
            let c6_4 = c6_2 * c6_2;
            let c6_8 = c6_4 * c6_4;
            let c6_18 = c6_8 * c6_8 * c6_2;
            let c12 = abs(cos(6.0 * (ang + 0.2617994 + seed * 0.17)));
            let c12_2 = c12 * c12;
            let c12_4 = c12_2 * c12_2;
            let c12_8 = c12_4 * c12_4;
            let c12_16 = c12_8 * c12_8;
            let c12_28 = c12_16 * c12_8 * c12_4;
            let scint = 0.72 + 0.28 * sin(ang * 24.0 + r * 0.14 - ph * 3.1 + seed);
            let twinkle = 0.80 + 0.20 * blink_mod;
            let ray_prof = (0.72 * c6_18 + 0.42 * c12_28) * scint * twinkle + 0.22 * exp(-r / 9.5);
            let r_taper = 1.0 - smoothstep(0.28, 1.0, r / max(star_rad, 1.0));
            let rp = vec3<f32>(r) / disp_corona;
            let r_fall = (vec3<f32>(1.0) / (vec3<f32>(1.0) + rp / 12.0))
                * (vec3<f32>(1.0) / (vec3<f32>(1.0) + rp / 26.0));
            acc = acc + src * r_fall * (a.z * GLARE_STAR_CORONA_GAIN * burst_star * ray_prof * r_taper);
        }
    }
    return select(max(acc, vec3<f32>(0.0)), vec3<f32>(0.0), any(acc != acc));
}

/// Continuous HDR horizontal bloom streak + localized dazzle halo + tunnel-exit bloom veil
/// reading the already-resident half-res HDR `bloom_tex` (`f(0) = 0` strictly black-floor safe).
fn cam_adapt_glare_bloom(uv: vec2<f32>, dims: vec2<f32>, e_exp: f32, eff_b: f32, eff_v: f32) -> vec3<f32> {
    if (!(e_exp > 1e-6) || !(skyu.bloom.w > 0.5) || (SF_PHOTO_MODE && cine.bloom.y > 0.5)) {
        return vec3<f32>(0.0);
    }
    var out = vec3<f32>(0.0);
    // Center tap: localized over-white dazzle halo + transient tunnel-exit bloom-proportional veil.
    let bc = max(textureSampleLevel(bloom_tex, ph_lin, uv, 0.0).rgb, vec3<f32>(0.0)) * e_exp;
    let yc = dot(bc, CAM_LW);
    if (eff_b > 0.0 && yc > GLARE_BLOOM_KNEE.x) {
        let gc = smoothstep(GLARE_BLOOM_KNEE.x, GLARE_BLOOM_KNEE.y, yc) * max(yc - GLARE_BLOOM_KNEE.x, 0.0) / max(yc, 1e-4);
        out = out + bc * (gc * GLARE_HALO_GAIN * eff_b);
    }
    if (eff_v > 0.0) {
        out = out + bc * (GLARE_VEIL_GAIN * eff_v);
    }
    if (!(eff_b > 0.0)) {
        return select(max(out, vec3<f32>(0.0)), vec3<f32>(0.0), any(out != out));
    }
    let burst_streak = pow(max(eff_b, 1e-6), 1.15);
    let anam_k = select(1.0, 0.70, SF_CAM_ANAMORPHIC);
    let dx_per_1080 = (dims.y / 1080.0) / max(dims.x, 1.0);
    let taps = array<f32, 6>(
        GLARE_BLOOM_TAPS_A.x, GLARE_BLOOM_TAPS_A.y, GLARE_BLOOM_TAPS_A.z, GLARE_BLOOM_TAPS_A.w,
        GLARE_BLOOM_TAPS_B.x, GLARE_BLOOM_TAPS_B.y,
    );
    let wts = array<f32, 6>(
        GLARE_BLOOM_WEIGHTS_A.x, GLARE_BLOOM_WEIGHTS_A.y, GLARE_BLOOM_WEIGHTS_A.z, GLARE_BLOOM_WEIGHTS_A.w,
        GLARE_BLOOM_WEIGHTS_B.x, GLARE_BLOOM_WEIGHTS_B.y,
    );
    var acc = vec3<f32>(0.0);
    for (var k = 0; k < 6; k = k + 1) {
        let du = taps[k] * dx_per_1080;
        let b_l = max(textureSampleLevel(bloom_tex, ph_lin, vec2<f32>(clamp(uv.x - du, 0.0, 1.0), uv.y), 0.0).rgb, vec3<f32>(0.0)) * e_exp;
        let b_r = max(textureSampleLevel(bloom_tex, ph_lin, vec2<f32>(clamp(uv.x + du, 0.0, 1.0), uv.y), 0.0).rgb, vec3<f32>(0.0)) * e_exp;
        let yl = dot(b_l, CAM_LW);
        let yr = dot(b_r, CAM_LW);
        let gl = smoothstep(GLARE_BLOOM_KNEE.x, GLARE_BLOOM_KNEE.y, yl) * max(yl - GLARE_BLOOM_KNEE.x, 0.0) / max(yl, 1e-4);
        let gr = smoothstep(GLARE_BLOOM_KNEE.x, GLARE_BLOOM_KNEE.y, yr) * max(yr - GLARE_BLOOM_KNEE.x, 0.0) / max(yr, 1e-4);
        let sum_pair = b_l * gl + b_r * gr;
        let sy = dot(sum_pair, CAM_LW);
        if (sy > 1e-5) {
            let mx = max(sum_pair.r, max(sum_pair.g, sum_pair.b));
            let mn = min(sum_pair.r, min(sum_pair.g, sum_pair.b));
            let sat = (mx - mn) / max(mx, 1e-5);
            let tail_mix = (f32(k) / 5.0) * 0.22;
            let tinted = mix(sum_pair, vec3<f32>(sy) * GLARE_TINT, tail_mix * (1.0 - 0.65 * sat));
            acc = acc + tinted * wts[k];
        }
    }
    out = out + acc * (GLARE_BLOOM_GAIN * anam_k * burst_streak);
    return select(max(out, vec3<f32>(0.0)), vec3<f32>(0.0), any(out != out));
}

/// Solar disc transient dazzle burst (horizontal streak + shimmering ciliary corona)
/// gated strictly by visible solar disc energy (`cam_state.sun_e`, zero when occluded).
fn cam_adapt_glare_sun(pos: vec2<f32>, dims: vec2<f32>, eff_b: f32) -> vec3<f32> {
    if (!(eff_b > 0.0) || !(cam_state.sun_e > 1e-5)) {
        return vec3<f32>(0.0);
    }
    let le = log2(max(cam_state.sun_e, 1e-6));
    let s = smoothstep(CAM_FLARE_EV.x, CAM_FLARE_EV.y, le) * cine.cam2.y * eff_b;
    if (!(s > 0.0)) {
        return vec3<f32>(0.0);
    }
    let sc = skyu.vp * vec4<f32>(skyu.atmo.xyz, 0.0);
    if (sc.w <= 1e-6) {
        return vec3<f32>(0.0);
    }
    let suv = vec2<f32>(sc.x / sc.w * 0.5 + 0.5, 0.5 - sc.y / sc.w * 0.5);
    let sp = suv * dims;
    let px = max(dims.y / 1080.0, 1e-4);
    let d = (pos - sp) / px;
    let along = abs(d.x);
    let across = abs(d.y);
    let r = length(d);
    let burst_streak = pow(max(eff_b, 1e-6), 1.15);
    let burst_star = pow(max(eff_b, 1e-6), 1.45);
    let len_px = GLARE_SUN_LEN_PX * (0.40 + 0.60 * burst_streak);
    let cor_px = GLARE_SUN_CORONA_PX * (0.35 + 0.65 * burst_star);
    if (along > len_px && r > cor_px) {
        return vec3<f32>(0.0);
    }
    let key = max(look.key.rgb, vec3<f32>(0.0));
    let col = mix(vec3<f32>(1.0), key / max(dot(key, CAM_LW), 1e-6), 0.50);
    let ph = cam_state.glare_phase;
    var out = vec3<f32>(0.0);
    if (along <= len_px && across <= 42.0) {
        let w = 4.5 + 0.018 * along;
        let v_band = exp(-(across * across) / (w * w));
        let h_fall = pow(1.0 + along / 48.0, -1.50) * (1.0 - smoothstep(0.32 * len_px, len_px, along));
        let tint = mix(col, GLARE_TINT, 0.24 * smoothstep(35.0, 260.0, along));
        out = out + tint * (v_band * h_fall * GLARE_SUN_GAIN * burst_streak);
    }
    if (r <= cor_px) {
        let ang = atan2(d.y, d.x);
        let c6 = abs(cos(3.0 * ang));
        let c6_2 = c6 * c6;
        let c6_4 = c6_2 * c6_2;
        let c6_8 = c6_4 * c6_4;
        let c6_18 = c6_8 * c6_8 * c6_2;
        let c12 = abs(cos(6.0 * (ang + 0.2617994)));
        let c12_2 = c12 * c12;
        let c12_4 = c12_2 * c12_2;
        let c12_8 = c12_4 * c12_4;
        let c12_16 = c12_8 * c12_8;
        let c12_28 = c12_16 * c12_8 * c12_4;
        let scint = 0.78 + 0.22 * sin(ang * 24.0 + r * 0.11 - ph * 2.8);
        let ray_prof = (0.70 * c6_18 + 0.38 * c12_28) * scint + 0.20 * exp(-r / 18.0);
        let r_fall = (1.0 / (1.0 + r / 18.0)) * (1.0 / (1.0 + r / 42.0));
        let r_taper = 1.0 - smoothstep(0.30, 1.0, r / max(cor_px, 1.0));
        out = out + col * (GLARE_SUN_GAIN * 0.85 * burst_star * ray_prof * r_fall * r_taper);
    }
    return select(max(out * s, vec3<f32>(0.0)), vec3<f32>(0.0), any(out != out));
}

/// Combined post-TAA, pre-tonemap transient dark-to-light eye-adaptation glare (exposed linear HDR).
/// Warp-coherent early-out returns exact `vec3(0.0)` whenever steady-state is settled.
fn cam_adapt_glare(pos: vec2<f32>, uv: vec2<f32>, dims: vec2<f32>, e_exp: f32) -> vec3<f32> {
    if (!SF_CAM_ADAPT_GLARE) {
        return vec3<f32>(0.0);
    }
    let eff_b = smoothstep(GLARE_ENV_GATE.x, GLARE_ENV_GATE.y, cam_state.glare_burst);
    let eff_v = smoothstep(GLARE_ENV_GATE.x, GLARE_ENV_GATE.y, cam_state.glare_veil);
    if (!(eff_b > 0.0) && !(eff_v > 0.0)) {
        return vec3<f32>(0.0);
    }
    let stars = cam_adapt_glare_stars(pos, dims, eff_b);
    let bloom = cam_adapt_glare_bloom(uv, dims, e_exp, eff_b, eff_v);
    let sun = cam_adapt_glare_sun(pos, dims, eff_b);
    let sum = max(stars + bloom + sun, vec3<f32>(0.0));
    let cap = vec3<f32>(GLARE_MAX_ADD);
    let soft = sum / (vec3<f32>(1.0) + sum / cap);
    return select(min(soft, cap), vec3<f32>(0.0), any(sum != sum));
}
