// (`--hyper-tonemap`, `// sf:HYPER_TONEMAP+`; CPU reference: `hyper_tonemap.rs`)
// Unified, razor-sharp global camera & sensitometric AgX tone mapper compiled
// into `look_cine_camera.wgsl` ONLY when `ShaderFeatures::hyper_tonemap` is on.

fn cam_hyper_softplus(x: f32) -> f32 {
    return max(x, 0.0) + log(1.0 + exp(-abs(x)));
}

/// C1 monotonic sensitometric log-EV curve (grounded mid-tone snap, anchored H&D shadow
/// toe with deep-brick readability cushion, smooth night specular lift, and high luminous
/// power-rational highlight shoulder). Exact `f(0) = 0`, `f(0.18) = HYPER_MID_GREY`.
fn cam_hyper_curve_1d(x: f32, day: f32) -> f32 {
    if (!(x > 0.0)) {
        return 0.0;
    }
    let night = 1.0 - day;
    let u0 = log2(max(x, 1e-10) / 0.18);
    let sp_nu = cam_hyper_softplus((u0 - HYPER_NIGHT_SPEC_KNEE) / HYPER_NIGHT_SPEC_WIDTH);
    let u = u0 + HYPER_NIGHT_SPEC_BOOST * night * HYPER_NIGHT_SPEC_WIDTH * (sp_nu - HYPER_NIGHT_SPEC_SP0);

    let mid = mix(HYPER_MID_SLOPE.x, HYPER_MID_SLOPE.y, day);
    let deep = mix(HYPER_DEEP_SLOPE.x, HYPER_DEEP_SLOPE.y, day);
    let sp_tu = cam_hyper_softplus((u - HYPER_TOE_PIVOT) / HYPER_TOE_WIDTH);
    let sp_du = cam_hyper_softplus((u - HYPER_DEEP_PIVOT) / HYPER_DEEP_WIDTH);
    let u_s = deep * u
        + (HYPER_TOE_SLOPE - deep) * HYPER_DEEP_WIDTH * (sp_du - HYPER_DEEP_SP0)
        + (mid - HYPER_TOE_SLOPE) * HYPER_TOE_WIDTH * (sp_tu - HYPER_TOE_SP0);
    let y = HYPER_MID_GREY * exp2(u_s);
    if (y <= HYPER_SHOULDER_KNEE) {
        return clamp(y, 0.0, 1.0);
    }
    let d = (y - HYPER_SHOULDER_KNEE) / (1.0 - HYPER_SHOULDER_KNEE);
    let rolled = HYPER_SHOULDER_KNEE + (1.0 - HYPER_SHOULDER_KNEE) * (1.0 - pow(1.0 + d / HYPER_SHOULDER_POWER, -HYPER_SHOULDER_POWER));
    return clamp(rolled, 0.0, 1.0);
}

/// Soft Rec. 709 display gamut fit: preserves full `[0, 1]` luminous headroom untouched and
/// desaturates any channel above `1.0` smoothly toward its own luminance without single-channel clipping.
fn cam_hyper_fit_gamut(rgb: vec3<f32>) -> vec3<f32> {
    let c = max(rgb, vec3<f32>(0.0));
    let mx = max(c.r, max(c.g, c.b));
    if (!(mx > 1.0)) {
        return c;
    }
    let y = dot(c, CAM_LW);
    if (y >= 1.0) {
        return vec3<f32>(1.0);
    }
    let k = (1.0 - y) / max(mx - y, 1e-6);
    return clamp(vec3<f32>(y) + (c - vec3<f32>(y)) * k, vec3<f32>(0.0), vec3<f32>(1.0));
}

/// Neutral-safe bimodal Oklab color rendering & clear-sky cerulean preservation.
/// Keeps neutral asphalt/concrete (`C <= HYPER_NEUTRAL.x`) strictly untouched while
/// restoring clean photographic mid-tone and sky separation without over-saturation.
fn cam_hyper_color_render(rgb: vec3<f32>, day: f32) -> vec3<f32> {
    let x = max(rgb, vec3<f32>(0.0));
    let lab = cam_oklab(x);
    let ch = length(lab.yz);
    if (!(ch > 1e-6)) {
        return x;
    }
    let n_mask = smoothstep(HYPER_NEUTRAL.x, HYPER_NEUTRAL.y, ch);
    if (!(n_mask > 0.0)) {
        return x;
    }
    let l = clamp(lab.x, 0.0, 1.0);
    let q = ch / HYPER_CHROMA_SOFT;
    let v_soft = 1.0 / (1.0 + q * q);
    let l_env = smoothstep(0.14, 0.30, l) * (1.0 - smoothstep(0.84, 0.96, l));
    let uab = lab.yz / ch;
    let d_sky = acos(clamp(dot(uab, vec2<f32>(-0.42261826, -0.90630779)), -1.0, 1.0));
    let w_sky = (1.0 - smoothstep(0.0, 0.65, d_sky))
        * smoothstep(0.42, 0.66, l)
        * (1.0 - smoothstep(0.88, 0.98, l))
        * day
        * n_mask;
    let k = (1.0 + (HYPER_CHROMA_GAIN - 1.0) * n_mask * v_soft * l_env)
        * (1.0 + HYPER_SKY_CHROMA_ADD * w_sky * v_soft);
    let out = max(cam_oklab_inv(vec3<f32>(l, lab.yz * k)), vec3<f32>(0.0));
    return cam_hyper_fit_gamut(out);
}

/// Unified Rec. 709 inset -> sensitometric C1 curve -> outset -> soft gamut ->
/// neutral-safe bimodal Oklab color rendering. Returns display-linear Rec. 709 in `[0, 1]`.
fn cam_hyper_tonemap(x0: vec3<f32>, day: f32) -> vec3<f32> {
    // Column-major Rec. 709 -> inset working space (rows sum to 1.0 exactly).
    let m_in = mat3x3<f32>(
        vec3<f32>(0.870, 0.038, 0.036),
        vec3<f32>(0.072, 0.896, 0.068),
        vec3<f32>(0.058, 0.066, 0.896),
    );
    // Column-major exact inverse outset back to Rec. 709 (rows sum to 1.0 exactly).
    let m_out = mat3x3<f32>(
        vec3<f32>(1.156085637, -0.045865289, -0.042969022),
        vec3<f32>(-0.087710559, 1.125825436, -0.081918024),
        vec3<f32>(-0.068375078, -0.079960147, 1.124887046),
    );
    let vi = m_in * max(x0, vec3<f32>(0.0));
    let vc = vec3<f32>(
        cam_hyper_curve_1d(vi.r, day),
        cam_hyper_curve_1d(vi.g, day),
        cam_hyper_curve_1d(vi.b, day),
    );
    let vo = mix(vc, m_out * vc, HYPER_OUTSET_MIX);
    let base = cam_hyper_fit_gamut(vo);
    return cam_hyper_color_render(base, day);
}

/// Physical ISO-coupled luminance-only sensor noise on exposed scene-linear light:
/// clean at base ISO in daylight (~0.38 code values at middle grey), rising naturally
/// with ISO gain at twilight/night; chromaticity preserved, zero colored film-grain blotches.
fn cam_hyper_sensor_noise(x: vec3<f32>, pos: vec2<f32>, seed: u32, e: f32) -> vec3<f32> {
    let xc = max(x, vec3<f32>(0.0));
    let y = dot(xc, CAM_LW);
    if (!(y > 1e-9)) {
        return xc;
    }
    let ev = log2(max(0.18 * SN_CD_PER_UNIT / max(e, 1e-30), 1e-30) * 100.0 / SN_METER_K);
    let iso = clamp(100.0 * exp2(SN_ISO_LIMIT_EV - ev), SN_ISO_BASE, SN_ISO_MAX);
    let g = clamp(iso / SN_ISO_BASE, 1.0, 16.0);
    let sig = sqrt(g * SN_SHOT_A * y + g * g * HYPER_NIGHT_READ_B);
    let p = vec2<i32>(pos);
    let u1 = max(0.5 * (ph_rand(p, seed, 31u) + 1.0), 1e-7);
    let u2 = 0.5 * (ph_rand(p, seed, 32u) + 1.0);
    let n = sqrt(-2.0 * log(u1)) * cos(6.2831853 * u2);
    // Keep pure black strictly anchored and fade gently out in clipped highlights.
    let env = smoothstep(0.001, 0.012, y) * (1.0 - smoothstep(1.2, 3.2, y));
    return max(xc * (1.0 + n * (sig * env) / y), vec3<f32>(0.0));
}

/// Edge-guarded non-ringing RCAS + micro-clarity sharpen (zero overshoot halos on skylines/wires).
fn cam_hyper_sharpen(p: vec2<i32>, c: vec3<f32>, e: f32, strength: f32) -> vec3<f32> {
    let dims = vec2<i32>(textureDimensions(hdr));
    let lc0 = dot(c, CAM_LW) * e;
    let ec = lc0 / (1.0 + lc0);
    let o = array<vec2<i32>, 4>(vec2<i32>(0, -1), vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, 1));
    var mn4 = 1.0;
    var mx4 = 0.0;
    var sum = 0.0;
    for (var k = 0; k < 4; k = k + 1) {
        let v = max(textureLoad(hdr, clamp(p + o[k], vec2<i32>(0), dims - 1), 0).rgb, vec3<f32>(0.0));
        let l0 = dot(v, CAM_LW) * e;
        let l = select(l0 / (1.0 + l0), ec, l0 != l0);
        mn4 = min(mn4, l);
        mx4 = max(mx4, l);
        sum = sum + l;
    }
    let mn = min(mn4, ec);
    let mx = max(mx4, ec);
    let hit_min = mn / max(4.0 * mx4, 1e-6);
    let hit_max = (1.0 - mx) / min(4.0 * mn4 - 4.0, -1e-6);
    let nz = 1.0 - 0.5 * clamp(abs(0.25 * sum - ec) / max(mx - mn, 1e-6), 0.0, 1.0);
    let gate = smoothstep(CAM_SHARPEN_GATE.x, CAM_SHARPEN_GATE.y, (mx - mn) / max(mx, 1e-5));
    let lobe = max(-0.1875, min(max(-hit_min, hit_max), 0.0)) * strength * nz * gate;
    var ls = clamp((lobe * sum + ec) / (4.0 * lobe + 1.0), 0.0, 0.999);
    if (SF_CAM_SHARPEN && cine.cam5.y > 0.0) {
        let od = array<vec2<i32>, 4>(vec2<i32>(-1, -1), vec2<i32>(1, -1), vec2<i32>(-1, 1), vec2<i32>(1, 1));
        var dsum = 0.0;
        var mn9 = mn;
        var mx9 = mx;
        for (var k = 0; k < 4; k = k + 1) {
            let v = max(textureLoad(hdr, clamp(p + od[k], vec2<i32>(0), dims - 1), 0).rgb, vec3<f32>(0.0));
            let l0 = dot(v, CAM_LW) * e;
            let l = select(l0 / (1.0 + l0), ec, l0 != l0);
            mn9 = min(mn9, l);
            mx9 = max(mx9, l);
            dsum = dsum + l;
        }
        let blur = (4.0 * ec + 2.0 * sum + dsum) / 16.0;
        // Guard high-contrast silhouettes against bright sky so poles/wires never ring.
        let sil = 1.0 - smoothstep(0.18, 0.45, (mx9 - mn9) / max(mx9, 1e-5));
        let amt = cine.cam5.y * nz * gate * sil;
        ls = clamp(ls + amt * (ec - blur), max(mn9, 0.0), min(mx9, 0.999));
    }
    let ratio = (ls / (1.0 - ls)) / max(lc0, 1e-9);
    return c * select(1.0, clamp(ratio, 0.5, 2.0), lc0 > 1e-9);
}

/// Complete unified hyper-real camera display pass (`--hyper-tonemap`).
/// Executes cleanly post-TAA in one pass: optical CA -> non-ringing sharpen ->
/// energy-conserving bloom (no muddy red film halation) -> daylight-anchored WB ->
/// restrained coated-prime cos^4 vignette -> single global physical exposure ->
/// restrained flare + full `--anamorphic-lens` HDR streaks -> ISO sensor noise ->
/// unified C1 sensitometric AgX + neutral-safe Oklab color -> sRGB -> dither.
fn cine_camera_hyper(pos: vec2<f32>, dims: vec2<f32>) -> vec4<f32> {
    let centre = textureLoad(hdr, vec2<i32>(pos), 0);
    var c = cam_lens(pos, dims, centre.rgb);
    let pillar5_dof = SF_DOF && (u32(look.fog_color.w + 0.5) & 16u) != 0u;
    var coc0 = 0.0;
    if (!pillar5_dof) {
        coc0 = cam_coc(centre.a, dims);
        if (coc0 > 1.25) {
            c = cam_dof(pos, dims, c, centre.a, coc0);
        }
    }
    if (any(c != c)) {
        c = vec3<f32>(0.0);
    }
    c = clamp(c, vec3<f32>(0.0), vec3<f32>(65504.0));
    let e0 = look.key.w;
    let g_exp = select(1.0, clamp(cam_state.gain, 0.015625, 64.0), cam_state.init > 0.5 && cam_state.gain > 0.0 && cam_state.gain == cam_state.gain);
    let e_exp = e0 * g_exp;

    // 1. Razor-sharp edge-guarded RCAS + micro-clarity (skipped inside DoF blur).
    let sharp_s = select(CAM_SHARPEN, cine.cam5.w, SF_CAM_SHARPEN);
    c = mix(cam_hyper_sharpen(vec2<i32>(pos), c, e_exp, sharp_s), c, smoothstep(0.6, 1.5, coc0));

    // 2. Energy-conserving optical bloom (no muddy red 35mm halation wash).
    if (skyu.bloom.w > 0.5 && !(SF_PHOTO_MODE && cine.bloom.y > 0.5)) {
        let uv = pos / dims;
        let b = max(textureSampleLevel(bloom_tex, ph_lin, uv, 0.0).rgb, vec3<f32>(0.0));
        let g_bloom = clamp(g_exp, 0.0625, 16.0);
        let part = cam_bloom_part(c, e0 * g_bloom);
        c = max(c - part, vec3<f32>(0.0)) + b;
    }

    // 3. Daylight-anchored physical white balance (`cine.cam7.w` blends gentle AWB strictly at clear midday
    //    so golden-hour warmth and night tungsten/LED separation remain 100% intact).
    var wbg = vec3<f32>(1.0);
    if (SF_CAM_WB && cam_state.wb_ok > 0.5 && cine.cam7.w > 0.001) {
        let awb = clamp(vec3<f32>(cam_state.wb_r, cam_state.wb_g, cam_state.wb_b), vec3<f32>(0.85), vec3<f32>(1.18));
        wbg = mix(vec3<f32>(1.0), awb, clamp(cine.cam7.w, 0.0, 0.35));
        c = c * wbg;
    }

    // 4. Restrained coated-prime cos^4 optical falloff (~10% at 16:9 corners).
    let tf = vec2<f32>(skyu.cluster.z * skyu.cluster.w, skyu.cluster.z);
    let a = (pos / dims * 2.0 - 1.0) * tf;
    let c2 = 1.0 / (1.0 + dot(a, a));
    let vig = 1.0 - HYPER_VIGNETTE * (1.0 - c2 * c2);
    c = c * vig;

    // 5. Single global physical exposure (no local bilateral shadow lift, no veiling floor).
    var x = c * e_exp;

    // 6. Optical lens flare & full `--anamorphic-lens` cylindrical streaks in exposed HDR pre-tonemap.
    x = x + cam_flare(pos, dims) * (wbg * vig);
    if (SF_CAM_FLARE) {
        let sp_k = select(0.42, 0.32, SF_CAM_ANAMORPHIC);
        x = x + cam_spikes(pos, dims) * (wbg * vig * sp_k);
    }
    if (SF_CAM_ANAMORPHIC) {
        x = x + cam_anamorphic(pos, pos / dims, dims, e_exp) * (wbg * vig);
    }
    if (SF_CAM_ADAPT_GLARE) {
        x = x + cam_adapt_glare(pos, pos / dims, dims, e_exp) * (wbg * vig);
    }

    // 7. Physical ISO-coupled luminance sensor noise (clean in daylight, natural at night).
    let seed = u32(max(look.post2.w, 0.0)) % 4096u;
    x = cam_hyper_sensor_noise(x, pos, seed, e_exp);

    // 8. Unified C1 sensitometric AgX inset/outset + neutral-safe bimodal Oklab color rendering.
    let alt_deg = degrees(asin(clamp(look.sun.y, -1.0, 1.0)));
    let dt_day = clamp((alt_deg + 9.0) / 11.0, 0.0, 1.0);
    let day = dt_day * dt_day * (3.0 - 2.0 * dt_day);
    var d = to_srgb(cam_hyper_tonemap(x, day));

    // 9. Triangular display dither (+-1 step of 8-bit) to prevent dark-toe and sky banding.
    let amp = look.post2.y;
    let n = hash(pos, look.post2.w) + hash(pos.yx * 1.31, look.post2.w + 3.7) - 1.0;
    d = clamp(d + vec3<f32>(n * amp), vec3<f32>(0.0), vec3<f32>(1.0));

    let meter_overlay = cine.cam2.z > 0.5 && pos.y < 70.0;
    if (meter_overlay) {
        let row = u32(pos.y / 10.0);
        let w = dims.x * 0.5;
        var v = 0.0;
        if (row == 0u) {
            v = clamp(log2(max(cam_state.sun_e, 1e-6)) / 10.0, 0.0, 1.0);
        } else if (row == 1u) {
            v = clamp(log2(max(cam_state.gain, 1e-6)) / 8.0 + 0.5, 0.0, 1.0);
        } else if (row == 2u) {
            v = clamp((cam_state.mean + 12.0) / 14.0, 0.0, 1.0);
        } else if (row == 3u) {
            v = clamp(cam_state.k_shadow, 0.0, 1.0);
        } else if (row == 4u) {
            v = clamp(0.5 * cam_state.k_high, 0.0, 1.0);
        } else if (row == 5u) {
            v = clamp(cam_state.lo / 10.0 + 1.0, 0.0, 1.0);
        } else {
            v = clamp(cam_state.focus, 0.0, 1.0);
        }
        let tick = fract(pos.x / (w / select(10.0, 8.0, row == 1u) + 1e-6) + 1e-4) < 0.01;
        d = select(vec3<f32>(0.05), select(vec3<f32>(1.0, 0.3, 0.2), vec3<f32>(0.3, 1.0, 0.4), row == 1u), pos.x < v * w);
        if (row == 2u && pos.x < v * w) {
            d = vec3<f32>(0.3, 0.5, 1.0);
        }
        if (tick) {
            d = vec3<f32>(1.0);
        }
    }
    return finish_output(d, select(x, vec3<f32>(0.0), meter_overlay));
}
