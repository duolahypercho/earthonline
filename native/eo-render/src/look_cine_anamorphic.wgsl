// (`--anamorphic-lens`, `SF_CAM_ANAMORPHIC`; anamorphic.rs)
// Physically grounded cylindrical-element anamorphic lens optics executed strictly
// post-TAA and pre-AgX tonemap in exposed scene-linear HDR (`look_cine_camera.wgsl`).
// Composed into the camera post pass only when `SF_CAM_ANAMORPHIC` is compiled in;
// a zero-cost stub stands in when off so `--no-anamorphic-lens` and `medium` stay
// bit-identical (`0.000 ms`).

/// Point-source horizontal cylindrical diffraction streaks from the meter's bright
/// point-source list (`cam_stars`: headlamps, ruby brake lights, underpass soffit
/// luminaires, streetlamps, signal lenses, and crisp daylight/golden-hour glints).
fn cam_anamorphic_stars(pos: vec2<f32>, dims: vec2<f32>) -> vec3<f32> {
    let n = min(cam_stars.count, CAM_FLARE_SOURCES);
    if (n == 0u) {
        return vec3<f32>(0.0);
    }
    let px = dims.y / 1080.0;
    let inv_px = 1.0 / max(px, 1e-4);
    let max_dy = 22.0 * px;
    let r0 = ANAM_STAR_FALLOFF.x;
    let p = ANAM_STAR_FALLOFF.y;
    var acc = vec3<f32>(0.0);
    for (var i = 0u; i < n; i = i + 1u) {
        let a = cam_stars.s[2u * i];
        let src = max(cam_stars.s[2u * i + 1u].rgb, vec3<f32>(0.0));
        let mx = max(src.r, max(src.g, src.b));
        let mn = min(src.r, min(src.g, src.b));
        let sat = (mx - mn) / max(mx, 1e-5);
        let d = pos - a.xy;
        let across_px = abs(d.y);
        let len_1080 = clamp(a.w * inv_px * ANAM_STAR_LEN_SCALE, ANAM_STAR_LEN_PX.x, ANAM_STAR_LEN_PX.y);
        let along = abs(d.x) * inv_px;
        let across = across_px * inv_px;
        if (across_px <= max_dy && along <= len_1080) {
            let w = ANAM_STAR_WIDTH.x + ANAM_STAR_WIDTH.y * along;
            let w_veil = w * ANAM_STAR_VEIL.x;
            let vw = ANAM_STAR_VEIL.y;
            let v_prof = (1.0 - vw) * exp(-(across * across) / (w * w)) / w
                + vw * exp(-(across * across) / (w_veil * w_veil)) / w_veil;
            let taper = 1.0 - smoothstep(0.30, 1.0, along / len_1080);
            let r = vec3<f32>(along) / ANAM_DISPERSION;
            let fall = pow(vec3<f32>(r0) / (vec3<f32>(r0) + r), vec3<f32>(p)) / ANAM_DISPERSION;
            let tail_t = smoothstep(0.06, 0.58, along / len_1080);
            // Preserve vivid ruby/amber tails on red brake lights & sodium lamps while giving
            // neutral/cool headlamps, soffit lights & chrome glints a sleek coated cyan-silver tail.
            let coat_w = ANAM_COAT_MIX * tail_t * (1.0 - 0.72 * sat);
            let tint = mix(src, ANAM_COAT_TINT, coat_w);
            let amp = pow(max(a.z, 0.0), 0.72) * ANAM_STAR_GAIN;
            acc = acc + tint * fall * (amp * v_prof * taper);
        }
        // Subtle Panavision C-Series / Cooke Anamorphic horizontal optical sheen/veiling ribbon
        // across upper highlights when a bright emitter sits near the frame's optical centre.
        if (a.z > 0.22 && across < 30.0) {
            let center_d = length((a.xy / max(dims, vec2<f32>(1.0))) - vec2<f32>(0.5));
            let center_k = 1.0 - smoothstep(0.08, 0.48, center_d);
            let sheen_len = clamp(len_1080 * 2.15, 160.0, 520.0);
            if (center_k > 0.005 && along < sheen_len) {
                let sw = 5.4 + 0.012 * along;
                let sv = exp(-(across * across) / (sw * sw));
                let sh = pow(1.0 + along / 68.0, -1.35) * (1.0 - smoothstep(0.40 * sheen_len, sheen_len, along));
                let sk = smoothstep(0.22, 1.35, a.z) * center_k * 0.026;
                let s_tint = mix(src, ANAM_COAT_TINT, 0.42 * (1.0 - 0.72 * sat));
                acc = acc + s_tint * (sk * sv * sh);
            }
        }
        // Restrained 2:1 elliptical anamorphic optical ghost mirrored across the optical centre
        // for genuinely intense bright emitters (headlamps, streetlamps), never midtone highlights.
        if (a.z > 0.35) {
            let gc = dims - a.xy;
            let g_rad = 19.0 * px;
            let q = (pos - gc) * vec2<f32>(1.65, 0.85);
            let gr = length(q);
            if (gr < 1.85 * g_rad) {
                let g_soft = 0.42 * g_rad;
                let g_body = 1.0 - smoothstep(g_rad - g_soft, g_rad + g_soft, gr);
                let g_rim = exp(-((gr - g_rad) * (gr - g_rad)) / max(0.07 * g_rad * g_rad, 1e-3));
                let g_k = smoothstep(0.35, 1.40, a.z) * 0.012;
                let g_tint = mix(src, ANAM_COAT_TINT, 0.45 * (1.0 - 0.55 * sat));
                acc = acc + g_tint * (g_k * (0.38 * g_body + 0.62 * g_rim));
            }
        }
    }
    let cap = vec3<f32>(ANAM_MAX_ADD);
    let soft = acc / (vec3<f32>(1.0) + acc / cap);
    return select(min(soft, cap), vec3<f32>(0.0), any(acc != acc));
}

/// Optical red-aware excess gate for `cam_anamorphic_bloom`: neutral sunlit concrete/walls/sky
/// have `max_rgb ~= luma` and stay strictly 0.0 below `ANAM_BLOOM_KNEE.x`, while saturated ruby
/// brake lights and amber/cobalt lamps are not penalized 4.7x by `0.2126` red luma weight.
fn cam_anam_bloom_sample(uv_s: vec2<f32>, e_exp: f32) -> vec3<f32> {
    let b = max(textureSampleLevel(bloom_tex, ph_lin, uv_s, 0.0).rgb, vec3<f32>(0.0)) * e_exp;
    let mx = max(b.r, max(b.g, b.b));
    let mn = min(b.r, min(b.g, b.b));
    let sat = (mx - mn) / max(mx, 1e-5);
    // Neutral sunlit walls/concrete/sky (`sat < 0.30`) keep exact Rec.709 luma (strictly 0.0);
    // saturated ruby brake lights & warm amber lamps recover full optical red-channel prominence.
    let y = max(dot(b, CAM_LW), mx * mix(0.38, 0.68, smoothstep(0.32, 0.74, sat)));
    if (!(y > ANAM_BLOOM_KNEE.x)) {
        return vec3<f32>(0.0);
    }
    let g = smoothstep(ANAM_BLOOM_KNEE.x, ANAM_BLOOM_KNEE.y, y) * (y - ANAM_BLOOM_KNEE.x) / max(y, 1e-4);
    return b * g;
}

/// 2-band continuous horizontal cylindrical glare streak across intense emitters, brake lights,
/// underpass luminaires, wet reflections, and specular glints using 8 dense overlapping core
/// tap pairs (`2.5..26 px` at 1080p) + 4 wide paired micro-box tail taps extending smoothly to
/// `~115 px` at 1080p on `bloom_tex` level 0 (zero ghost beading, zero sunlit-wall wash).
fn cam_anamorphic_bloom(uv: vec2<f32>, dims: vec2<f32>, e_exp: f32) -> vec3<f32> {
    if (!(e_exp > 1e-6) || !(skyu.bloom.w > 0.5) || (SF_PHOTO_MODE && cine.bloom.y > 0.5)) {
        return vec3<f32>(0.0);
    }
    let dx_per_1080 = (dims.y / 1080.0) / max(dims.x, 1.0);
    let core_taps = array<f32, 8>(
        ANAM_BLOOM_TAPS_A.x, ANAM_BLOOM_TAPS_A.y, ANAM_BLOOM_TAPS_A.z, ANAM_BLOOM_TAPS_A.w,
        ANAM_BLOOM_TAPS_B.x, ANAM_BLOOM_TAPS_B.y, ANAM_BLOOM_TAPS_B.z, ANAM_BLOOM_TAPS_B.w,
    );
    let core_wts = array<f32, 8>(
        ANAM_BLOOM_WEIGHTS_A.x, ANAM_BLOOM_WEIGHTS_A.y, ANAM_BLOOM_WEIGHTS_A.z, ANAM_BLOOM_WEIGHTS_A.w,
        ANAM_BLOOM_WEIGHTS_B.x, ANAM_BLOOM_WEIGHTS_B.y, ANAM_BLOOM_WEIGHTS_B.z, ANAM_BLOOM_WEIGHTS_B.w,
    );
    var acc = vec3<f32>(0.0);
    for (var k = 0; k < 8; k = k + 1) {
        let du = core_taps[k] * dx_per_1080;
        let sum_pair = cam_anam_bloom_sample(vec2<f32>(clamp(uv.x - du, 0.0, 1.0), uv.y), e_exp)
            + cam_anam_bloom_sample(vec2<f32>(clamp(uv.x + du, 0.0, 1.0), uv.y), e_exp);
        let mx = max(sum_pair.r, max(sum_pair.g, sum_pair.b));
        let sy = max(dot(sum_pair, CAM_LW), 0.35 * mx);
        if (sy > 1e-5) {
            let mn = min(sum_pair.r, min(sum_pair.g, sum_pair.b));
            let sat = (mx - mn) / max(mx, 1e-5);
            let tail_mix = (f32(k) / 11.0) * ANAM_COAT_MIX;
            let tinted = mix(sum_pair, vec3<f32>(sy) * ANAM_COAT_TINT, tail_mix * (1.0 - 0.78 * sat));
            acc = acc + tinted * core_wts[k];
        }
    }
    let tail_taps = array<f32, 4>(
        ANAM_BLOOM_TAPS_C.x, ANAM_BLOOM_TAPS_C.y, ANAM_BLOOM_TAPS_C.z, ANAM_BLOOM_TAPS_C.w,
    );
    let tail_spans = array<f32, 4>(
        ANAM_BLOOM_SPANS_C.x, ANAM_BLOOM_SPANS_C.y, ANAM_BLOOM_SPANS_C.z, ANAM_BLOOM_SPANS_C.w,
    );
    let tail_wts = array<f32, 4>(
        ANAM_BLOOM_WEIGHTS_C.x, ANAM_BLOOM_WEIGHTS_C.y, ANAM_BLOOM_WEIGHTS_C.z, ANAM_BLOOM_WEIGHTS_C.w,
    );
    for (var k = 0; k < 4; k = k + 1) {
        // 4-point continuous micro-box across `[tap - span, tap + span]` so bright near-edge
        // cobra heads render as a silky continuous horizontal streak with zero discrete beading.
        let s0 = (tail_taps[k] - 0.75 * tail_spans[k]) * dx_per_1080;
        let s1 = (tail_taps[k] - 0.25 * tail_spans[k]) * dx_per_1080;
        let s2 = (tail_taps[k] + 0.25 * tail_spans[k]) * dx_per_1080;
        let s3 = (tail_taps[k] + 0.75 * tail_spans[k]) * dx_per_1080;
        let cl = 0.25 * (
            cam_anam_bloom_sample(vec2<f32>(clamp(uv.x - s0, 0.0, 1.0), uv.y), e_exp) +
            cam_anam_bloom_sample(vec2<f32>(clamp(uv.x - s1, 0.0, 1.0), uv.y), e_exp) +
            cam_anam_bloom_sample(vec2<f32>(clamp(uv.x - s2, 0.0, 1.0), uv.y), e_exp) +
            cam_anam_bloom_sample(vec2<f32>(clamp(uv.x - s3, 0.0, 1.0), uv.y), e_exp)
        );
        let cr = 0.25 * (
            cam_anam_bloom_sample(vec2<f32>(clamp(uv.x + s0, 0.0, 1.0), uv.y), e_exp) +
            cam_anam_bloom_sample(vec2<f32>(clamp(uv.x + s1, 0.0, 1.0), uv.y), e_exp) +
            cam_anam_bloom_sample(vec2<f32>(clamp(uv.x + s2, 0.0, 1.0), uv.y), e_exp) +
            cam_anam_bloom_sample(vec2<f32>(clamp(uv.x + s3, 0.0, 1.0), uv.y), e_exp)
        );
        let sum_pair = cl + cr;
        let mx = max(sum_pair.r, max(sum_pair.g, sum_pair.b));
        let sy = max(dot(sum_pair, CAM_LW), 0.35 * mx);
        if (sy > 1e-5) {
            let mn = min(sum_pair.r, min(sum_pair.g, sum_pair.b));
            let sat = (mx - mn) / max(mx, 1e-5);
            let tail_mix = (f32(k + 8) / 11.0) * ANAM_COAT_MIX;
            let tinted = mix(sum_pair, vec3<f32>(sy) * ANAM_COAT_TINT, tail_mix * (1.0 - 0.78 * sat));
            // Gentle cylindrical chromatic dispersion along wide attenuated tails.
            let disp = mix(vec3<f32>(1.0), vec3<f32>(1.06, 1.00, 0.94), f32(k) / 3.0 * 0.45);
            acc = acc + tinted * disp * tail_wts[k];
        }
    }
    let out = acc * ANAM_BLOOM_GAIN;
    return select(min(out, vec3<f32>(ANAM_MAX_ADD * 0.72)), vec3<f32>(0.0), any(out != out));
}

/// Restrained horizontal solar cylindrical flare + 2 subtle 2:1 elliptical anamorphic ghosts,
/// gated strictly by visible solar disc energy (`cam_state.sun_e`, zero when building-occluded).
fn cam_anamorphic_sun(pos: vec2<f32>, dims: vec2<f32>) -> vec3<f32> {
    let le = log2(max(cam_state.sun_e, 1e-6));
    let s = smoothstep(CAM_FLARE_EV.x + 0.5, CAM_FLARE_EV.y + 0.5, le) * cine.cam2.y;
    if (s <= 0.0) {
        return vec3<f32>(0.0);
    }
    let sc = skyu.vp * vec4<f32>(skyu.atmo.xyz, 0.0);
    if (sc.w <= 1e-6) {
        return vec3<f32>(0.0);
    }
    let suv = vec2<f32>(sc.x / sc.w * 0.5 + 0.5, 0.5 - sc.y / sc.w * 0.5);
    let sp = suv * dims;
    let px = dims.y / 1080.0;
    let d = (pos - sp) / max(px, 1e-4);
    let key = max(look.key.rgb, vec3<f32>(0.0));
    let col = mix(vec3<f32>(1.0), key / max(dot(key, CAM_LW), 1e-6), 0.55);
    var out = vec3<f32>(0.0);
    // Horizontal cylindrical solar band (tight vertical ribbon, soft horizontal falloff).
    let along = abs(d.x);
    let across = abs(d.y);
    if (along < ANAM_SUN_LEN_PX && across < 34.0) {
        let w = ANAM_SUN_WIDTH_PX + 0.014 * along;
        let v_band = exp(-(across * across) / (w * w));
        let h_fall = pow(1.0 + along / 42.0, -1.65) * (1.0 - smoothstep(0.35 * ANAM_SUN_LEN_PX, ANAM_SUN_LEN_PX, along));
        let tint = mix(col, ANAM_COAT_TINT, 0.28 * smoothstep(30.0, 260.0, along));
        out = out + tint * (v_band * h_fall * ANAM_SUN_GAIN);
    }
    // Two restrained 2:1 elliptical (anamorphic squeeze) coated ghosts along the optical axis.
    let axis = vec2<f32>(0.5) - suv;
    for (var i = 0; i < 2; i = i + 1) {
        let frac = select(1.55, 0.72, i == 0);
        let rad = select(46.0, 26.0, i == 0) * px;
        let g_tint = select(vec3<f32>(0.55, 0.80, 1.0), vec3<f32>(1.0, 0.72, 0.44), i == 0);
        let gc = (suv + axis * frac) * dims;
        // 2:1 vertically elongated elliptical bokeh/ghost signature of a 2x anamorphic iris.
        let q = (pos - gc) * vec2<f32>(1.65, 0.85);
        let r = length(q);
        let soft = 0.35 * rad;
        let body = 1.0 - smoothstep(rad - soft, rad + soft, r);
        let rim = exp(-((r - rad) * (r - rad)) / max(0.05 * rad * rad, 1e-3));
        out = out + g_tint * (0.018 * (0.35 * body + 0.65 * rim));
    }
    return min(out * s, vec3<f32>(ANAM_MAX_ADD * 0.75));
}

/// Combined post-TAA, pre-tonemap scene-linear anamorphic optical response (exposed linear units).
fn cam_anamorphic(pos: vec2<f32>, uv: vec2<f32>, dims: vec2<f32>, e_exp: f32) -> vec3<f32> {
    if (!SF_CAM_ANAMORPHIC) {
        return vec3<f32>(0.0);
    }
    let stars = cam_anamorphic_stars(pos, dims);
    let spec = cam_anamorphic_bloom(uv, dims, e_exp);
    let sun = cam_anamorphic_sun(pos, dims);
    let sum = stars + spec + sun;
    let cap = vec3<f32>(ANAM_MAX_ADD);
    // Smooth C1 soft-shoulder so overlapping Ferry Building floodlights, Great Nave glow, and
    // Embarcadero streetlamp clusters roll off into AgX cleanly without blown horizontal bars.
    return min(sum / (vec3<f32>(1.0) + sum / cap), cap);
}
