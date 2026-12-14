// (`--anamorphic-lens`, `SF_CAM_ANAMORPHIC`; anamorphic.rs)
// Physically grounded cylindrical-element anamorphic lens optics executed strictly
// post-TAA and pre-AgX tonemap in exposed scene-linear HDR (`look_cine_camera.wgsl`).
// Composed into the camera post pass only when `SF_CAM_ANAMORPHIC` is compiled in;
// a zero-cost stub stands in when off so `--no-anamorphic-lens` and `medium` stay
// bit-identical (`0.000 ms`).

/// Point-source horizontal cylindrical diffraction streaks from the meter's bright
/// point-source list (`cam_stars`: headlamps, streetlamps, signal lenses, bright glints).
fn cam_anamorphic_stars(pos: vec2<f32>, dims: vec2<f32>) -> vec3<f32> {
    let n = min(cam_stars.count, CAM_FLARE_SOURCES);
    if (n == 0u) {
        return vec3<f32>(0.0);
    }
    let px = dims.y / 1080.0;
    let max_dy = 18.0 * px;
    let r0 = ANAM_STAR_FALLOFF.x;
    let p = ANAM_STAR_FALLOFF.y;
    var acc = vec3<f32>(0.0);
    for (var i = 0u; i < n; i = i + 1u) {
        let a = cam_stars.s[2u * i];
        let d = pos - a.xy;
        let across_px = abs(d.y);
        if (across_px > max_dy) {
            continue;
        }
        let len_1080 = clamp(a.w / max(px, 1e-4) * ANAM_STAR_LEN_SCALE, ANAM_STAR_LEN_PX.x, ANAM_STAR_LEN_PX.y);
        let along = abs(d.x) / max(px, 1e-4);
        if (along > len_1080) {
            continue;
        }
        let across = across_px / max(px, 1e-4);
        let w = ANAM_STAR_WIDTH.x + ANAM_STAR_WIDTH.y * along;
        let w_veil = w * ANAM_STAR_VEIL.x;
        let vw = ANAM_STAR_VEIL.y;
        let v_prof = (1.0 - vw) * exp(-(across * across) / (w * w)) / w
            + vw * exp(-(across * across) / (w_veil * w_veil)) / w_veil;
        let taper = 1.0 - smoothstep(0.32, 1.0, along / len_1080);
        let r = vec3<f32>(along) / ANAM_DISPERSION;
        let fall = pow(vec3<f32>(r0) / (vec3<f32>(r0) + r), vec3<f32>(p)) / ANAM_DISPERSION;
        let src = max(cam_stars.s[2u * i + 1u].rgb, vec3<f32>(0.0));
        let mx = max(src.r, max(src.g, src.b));
        let mn = min(src.r, min(src.g, src.b));
        let sat = (mx - mn) / max(mx, 1e-5);
        let tail_t = smoothstep(0.08, 0.65, along / len_1080);
        let coat_w = ANAM_COAT_MIX * tail_t * (1.0 - 0.55 * sat);
        let tint = mix(src, ANAM_COAT_TINT, coat_w);
        acc = acc + tint * fall * (a.z * ANAM_STAR_GAIN * v_prof * taper);
    }
    let cap = vec3<f32>(ANAM_MAX_ADD);
    let soft = acc / (vec3<f32>(1.0) + acc / cap);
    return select(min(soft, cap), vec3<f32>(0.0), any(acc != acc));
}

/// Continuous horizontal cylindrical glare streak across intense over-white speculars,
/// storefront neon tubes, wet-pavement reflections, and headlamps using 8 dense overlapping
/// symmetric horizontal bilinear tap pairs on the already-resident post-TAA HDR `bloom_tex`
/// (steps <= 4.5 px at 1080p, strictly inside compact lamp core FWHM to prevent ghost beading).
/// Skips `bloom_tex` whenever photo mode already composited bloom upstream (`SF_PHOTO_MODE && cine.bloom.y > 0.5`).
fn cam_anamorphic_bloom(uv: vec2<f32>, dims: vec2<f32>, e_exp: f32) -> vec3<f32> {
    if (!(e_exp > 1e-6) || !(skyu.bloom.w > 0.5) || (SF_PHOTO_MODE && cine.bloom.y > 0.5)) {
        return vec3<f32>(0.0);
    }
    let dx_per_1080 = (dims.y / 1080.0) / max(dims.x, 1.0);
    let taps = array<f32, 8>(
        ANAM_BLOOM_TAPS_A.x, ANAM_BLOOM_TAPS_A.y, ANAM_BLOOM_TAPS_A.z, ANAM_BLOOM_TAPS_A.w,
        ANAM_BLOOM_TAPS_B.x, ANAM_BLOOM_TAPS_B.y, ANAM_BLOOM_TAPS_B.z, ANAM_BLOOM_TAPS_B.w,
    );
    let wts = array<f32, 8>(
        ANAM_BLOOM_WEIGHTS_A.x, ANAM_BLOOM_WEIGHTS_A.y, ANAM_BLOOM_WEIGHTS_A.z, ANAM_BLOOM_WEIGHTS_A.w,
        ANAM_BLOOM_WEIGHTS_B.x, ANAM_BLOOM_WEIGHTS_B.y, ANAM_BLOOM_WEIGHTS_B.z, ANAM_BLOOM_WEIGHTS_B.w,
    );
    var acc = vec3<f32>(0.0);
    for (var k = 0; k < 8; k = k + 1) {
        let du = taps[k] * dx_per_1080;
        let b_l = max(textureSampleLevel(bloom_tex, ph_lin, vec2<f32>(clamp(uv.x - du, 0.0, 1.0), uv.y), 0.0).rgb, vec3<f32>(0.0)) * e_exp;
        let b_r = max(textureSampleLevel(bloom_tex, ph_lin, vec2<f32>(clamp(uv.x + du, 0.0, 1.0), uv.y), 0.0).rgb, vec3<f32>(0.0)) * e_exp;
        let yl = dot(b_l, CAM_LW);
        let yr = dot(b_r, CAM_LW);
        let gl = smoothstep(ANAM_BLOOM_KNEE.x, ANAM_BLOOM_KNEE.y, yl) * max(yl - ANAM_BLOOM_KNEE.x, 0.0) / max(yl, 1e-4);
        let gr = smoothstep(ANAM_BLOOM_KNEE.x, ANAM_BLOOM_KNEE.y, yr) * max(yr - ANAM_BLOOM_KNEE.x, 0.0) / max(yr, 1e-4);
        // Subtle wavelength-dependent cyan coating shift on far taps while keeping red/amber neon warm.
        let tail_mix = (f32(k) / 7.0) * 0.24;
        let cl = b_l * gl;
        let cr = b_r * gr;
        let sum_pair = cl + cr;
        let sy = dot(sum_pair, CAM_LW);
        if (sy > 1e-5) {
            let mx = max(sum_pair.r, max(sum_pair.g, sum_pair.b));
            let mn = min(sum_pair.r, min(sum_pair.g, sum_pair.b));
            let sat = (mx - mn) / max(mx, 1e-5);
            let tinted = mix(sum_pair, vec3<f32>(sy) * ANAM_COAT_TINT, tail_mix * (1.0 - 0.65 * sat));
            acc = acc + tinted * wts[k];
        }
    }
    let out = acc * ANAM_BLOOM_GAIN;
    return select(min(out, vec3<f32>(ANAM_MAX_ADD * 0.65)), vec3<f32>(0.0), any(out != out));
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
