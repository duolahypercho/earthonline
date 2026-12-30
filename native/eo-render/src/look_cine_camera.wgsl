// The camera model's post path (`--cine-camera`, camera track; cine_post.rs
// lists the steps). Composed after look_cine.wgsl (its bindings, the grade's
// table), the photo finish's noise source (`ph_rand`), and
// cine_post.rs's camera constants (`CAM_*`), `cam_bloom_part` and the
// meter's bindings (`cam_state`, `cam_grid`). Called from `cine_fs` only when
// the model is compiled in (`SF_CAMERA`) and on.

const CAM_LW: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

// sf:PALACE_LAGOON+
// One continuous adaptation volume over the lagoon and both peristyles.
// The photographic daytime and weather weights already track the sky.
fn palace_day() -> f32 {
    let delta = vec3<f32>(look.cam_pos.xz - PALACE_XZ, look.cam_pos.y);
    return (1.0 - smoothstep(135.0, 210.0, length(delta))) * clamp(cine.grade.w, 0.0, 1.0);
}

// Keep shadow hue through the toe and hand the brightest clouds to AgX.
// Multiplication keeps scene black at zero and leaves the print grain alone.
fn palace_daylight(x: vec3<f32>) -> vec3<f32> {
    let y = max(dot(x, CAM_LW), 0.0);
    let cloud = smoothstep(0.28, 0.85, look.wx.x);
    let fill = 0.18 / (0.18 + y);
    let cool = smoothstep(0.31, 0.94, y) * cloud;
    let balance = mix(vec3<f32>(1.045, 1.013, 0.943), vec3<f32>(0.986, 1.003, 1.105), cool);
    let gain = 1.0 + (0.08 + 0.30 * cloud) * fill;
    // At low sun, a single neutral white balance greys the blue skylight.
    // Adapt cool illuminants separately. Scale by scene luminance to avoid
    // lifting the black point in silhouettes and deeply shaded recesses.
    let morning = (1.0 - smoothstep(0.26, 0.63, look.sun.y)) * (1.0 - cloud);
    let chroma = (x.b - x.r) / max(y, 0.001);
    let skylight = smoothstep(-0.12, 0.13, chroma);
    let bright = smoothstep(0.056, 0.29, y);
    let marine = mix(vec3<f32>(0.78, 0.96, 1.24), vec3<f32>(1.05, 1.92, 3.73), bright);
    // The exposed buff casting and rose shafts lose chroma in a hard
    // highlight push. Leave specular white free to pass through the knee.
    let chalk = smoothstep(1.15, 3.9, y);
    let stone = mix(vec3<f32>(0.85, 0.69, 0.46), vec3<f32>(1.08, 0.97, 0.91), chalk);
    let warm = mix(vec3<f32>(0.73, 1.01, 1.68), stone, bright);
    let illumination = mix(warm, marine, skylight);
    return max(x, vec3<f32>(0.0)) * balance * gain * mix(vec3<f32>(1.0), illumination, morning);
}
// sf:end
/// The camera's response in log2 about middle grey (cine_post.rs `tone_log`):
/// the contrast `CAM_CONTRAST` from the mid-tones up, easing to `CAM_TOE.x` in
/// the deep shadows (a softplus about `CAM_TOE.y` EV, `CAM_TOE.z` EV wide), so
/// the shadows roll into black over several stops as a cine camera's do.
/// (`--camera-print`) the deep shadows' slope and the curve's constant by the hour
/// (`cam8`: a print's black by day, the long toe at night).
fn cam_tone_log(u: vec3<f32>) -> vec3<f32> {
    let x = (u - vec3<f32>(CAM_TOE.y)) / CAM_TOE.z;
    let sp = max(x, vec3<f32>(0.0)) + log(vec3<f32>(1.0) + exp(-abs(x)));
    var lo = CAM_TOE.x;
    var k = CAM_TOE_K;
    if (SF_CAM_PRINT) {
        lo = cine.cam8.x;
        k = cine.cam8.y;
    }
    return lo * u + (CAM_CONTRAST - lo) * CAM_TOE.z * sp - vec3<f32>(k);
}

/// The filmic curve: an AgX-style log sigmoid applied per channel in an inset
/// gamut (the primaries pulled toward white), so a bright saturated colour
/// runs smoothly to white along its own hue instead of one channel clipping
/// into a flat plateau; then the outset back to Rec. 709. Scene value (middle
/// grey 0.18) -> display linear 0..1.
fn cam_agx(x0: vec3<f32>) -> vec3<f32> {
    // inset and outset (column-major), as published with Blender's AgX view.
    let m_in = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let m_out = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );
    var v = m_in * max(x0, vec3<f32>(0.0));
    // the camera's response about middle grey (`cam_tone_log`: a film's gamma over the
    // sigmoid's own in the mid-tones, a long toe under them).
    let g = log2(0.18);
    v = vec3<f32>(g) + cam_tone_log(log2(max(v, vec3<f32>(1e-10))) - vec3<f32>(g));
    v = clamp(v, vec3<f32>(CAM_AGX_LO), vec3<f32>(CAM_AGX_HI));
    v = (v - vec3<f32>(CAM_AGX_LO)) / (CAM_AGX_HI - CAM_AGX_LO);
    // the sigmoid (its sixth-order fit): display-encoded (about a 2.2 power).
    let v2 = v * v;
    let v4 = v2 * v2;
    v = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - vec3<f32>(0.00232);
    // the look's saturation on the encoded values (`CAM_SATURATION`).
    v = clamp(v, vec3<f32>(0.0), vec3<f32>(1.0));
    let l = dot(v, CAM_LW);
    v = vec3<f32>(l) + (v - vec3<f32>(l)) * CAM_SATURATION;
    v = pow(clamp(v, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
    return clamp(m_out * v, vec3<f32>(0.0), vec3<f32>(1.0));
}

/// (`--camera-tone`) the display gamut's soft edge (cine_post.rs `gamut`), display
/// linear in and out: a colour whose brightest channel passes the knee
/// (`CAM_TONE_GAMUT.x`) is brought under the rational curve that reaches 1 at
/// `CAM_TONE_GAMUT.y`, first by darkening it (`CAM_TONE_GAMUT.z` of the excess in
/// log, x its saturation: a grey is never darkened), then by desaturating it toward
/// its own luminance; never a channel clipped alone (the hour's warm balance on a
/// golden sky keeps its hue and gradient instead of an R 255 plateau).
fn cam_gamut(c0: vec3<f32>) -> vec3<f32> {
    var c = max(c0, vec3<f32>(0.0));
    let mx0 = max(c.r, max(c.g, c.b));
    let knee = CAM_TONE_GAMUT.x;
    if (!(mx0 > knee)) {
        return c;
    }
    let mn0 = min(c.r, min(c.g, c.b));
    let lim = CAM_TONE_GAMUT.y;
    let sk = (1.0 - knee) * (lim - knee) / ((lim - knee) - (1.0 - knee));
    let t = knee + (mx0 - knee) / (1.0 + (mx0 - knee) / sk);
    c = c * pow(t / mx0, CAM_TONE_GAMUT.z * (mx0 - mn0) / mx0);
    let l = dot(c, CAM_LW);
    let mx = max(c.r, max(c.g, c.b));
    if (l >= t) {
        return vec3<f32>(min(l, 1.0));
    }
    let k = select(1.0, min((t - l) / (mx - l), 1.0), mx > l + 1e-7);
    return clamp(vec3<f32>(l) + (c - vec3<f32>(l)) * k, vec3<f32>(0.0), vec3<f32>(1.0));
}

/// (`--one-camera`, CA1; CPU reference one_camera.rs `response_y`) a plain camera's response on
/// luminance: display-linear equal to the exposed scene (middle grey 0.18, slope 1) up to
/// `ONE_CAM_KNEE`, then a parabola flat at 1 at the saturation exposure `ONE_CAM_CLIP` (ISO 12232:
/// 7.8 x grey's), the colour scaled by its luminance's ratio and brought into the gamut by
/// `cam_gamut`'s soft edge, never a channel clipped alone.
fn cam_one_response_y(y: f32) -> f32 {
    if (!(y > 0.0)) {
        return 0.0;
    }
    if (y <= ONE_CAM_KNEE) {
        return y;
    }
    if (y >= ONE_CAM_CLIP) {
        return 1.0;
    }
    let t = y - ONE_CAM_KNEE;
    return ONE_CAM_KNEE + t - t * t / (2.0 * (ONE_CAM_CLIP - ONE_CAM_KNEE));
}

fn cam_one_response(x0: vec3<f32>) -> vec3<f32> {
    let x = max(x0, vec3<f32>(0.0));
    let y = dot(x, CAM_LW);
    if (!(y > 1e-10)) {
        return vec3<f32>(0.0);
    }
    return cam_gamut(x * (cam_one_response_y(y) / y));
}

/// (`--sensor-noise`, with `--one-camera`; sensor_noise.rs) the sensor's noise on the exposed light
/// `x` (display-linear, the meter's average at 0.18): luminance only, white, variance
/// g a y + g^2 b, g the ISO over base the camera picks for the scene's EV100 (eo-look
/// `tone::camera_iso`), the EV100 read from the exposure `e` (renderer units to display-linear)
/// as a reflected-light meter does (ISO 2720, K = 12.5).
fn cam_sensor_noise(x: vec3<f32>, pos: vec2<f32>, seed: u32, e: f32) -> vec3<f32> {
    let y = dot(max(x, vec3<f32>(0.0)), CAM_LW);
    let ev = log2(max(0.18 * SN_CD_PER_UNIT / max(e, 1e-30), 1e-30) * 100.0 / SN_METER_K);
    let iso = clamp(100.0 * exp2(SN_ISO_LIMIT_EV - ev), SN_ISO_BASE, SN_ISO_MAX);
    let g = iso / SN_ISO_BASE;
    let sig = sqrt(g * SN_SHOT_A * y + g * g * SN_READ_B);
    // a unit Gaussian per pixel and frame (Box-Muller on two of the pixel's uniforms)
    let p = vec2<i32>(pos);
    let u1 = max(0.5 * (ph_rand(p, seed, 21u) + 1.0), 1e-7);
    let u2 = 0.5 * (ph_rand(p, seed, 22u) + 1.0);
    let n = sqrt(-2.0 * log(u1)) * cos(6.2831853 * u2);
    if (!(y > 1e-10)) {
        return max(x, vec3<f32>(0.0));
    }
    return max(x * (1.0 + n * sig / y), vec3<f32>(0.0));
}

/// Linear sRGB -> Oklab (cine_post.rs `oklab`).
fn cam_oklab(c: vec3<f32>) -> vec3<f32> {
    let x = max(c, vec3<f32>(0.0));
    let lms = vec3<f32>(
        dot(x, vec3<f32>(0.4122214708, 0.5363325363, 0.0514459929)),
        dot(x, vec3<f32>(0.2119034982, 0.6806995451, 0.1073969566)),
        dot(x, vec3<f32>(0.0883024619, 0.2817188376, 0.6299787005)),
    );
    let q = pow(lms, vec3<f32>(1.0 / 3.0));
    return vec3<f32>(
        dot(q, vec3<f32>(0.2104542553, 0.7936177850, -0.0040720468)),
        dot(q, vec3<f32>(1.9779984951, -2.4285922050, 0.4505937099)),
        dot(q, vec3<f32>(0.0259040371, 0.7827717662, -0.8086757660)),
    );
}

/// Oklab -> linear sRGB (cine_post.rs `oklab_inv`).
fn cam_oklab_inv(c: vec3<f32>) -> vec3<f32> {
    let q = vec3<f32>(
        dot(c, vec3<f32>(1.0, 0.3963377774, 0.2158037573)),
        dot(c, vec3<f32>(1.0, -0.1055613458, -0.0638541728)),
        dot(c, vec3<f32>(1.0, -0.0894841775, -1.2914855480)),
    );
    let lms = q * q * q;
    return vec3<f32>(
        dot(lms, vec3<f32>(4.0767416621, -3.3077115913, 0.2309699292)),
        dot(lms, vec3<f32>(-1.2684380046, 2.6097574011, -0.3413193965)),
        dot(lms, vec3<f32>(-0.0041960863, -0.7034186147, 1.7076147010)),
    );
}

/// (`--camera-colour`; CPU reference camera_colour.rs `render`) the camera's colour rendering on
/// the display's linear light: the Oklab chroma C scaled by 1 + (G(L) - 1) v(C) n(C), G piecewise
/// linear in lightness through `CAM_COLOUR_L` / `CAM_COLOUR_GAIN`, v = 1 / (1 + (C / C_SOFT)^2) (a
/// strong colour gains less), n = smoothstep(C_NEUTRAL_LO, C_NEUTRAL, C) (greys and faint tints
/// keep their chroma); lightness and
/// hue kept; then the display gamut's soft edge (`cam_gamut`).
fn cam_colour(c0: vec3<f32>) -> vec3<f32> {
    let x = max(c0, vec3<f32>(0.0));
    let lab = cam_oklab(x);
    let ch = length(lab.yz);
    if (!(ch > 1e-6)) {
        return x;
    }
    let l = lab.x;
    var g = CAM_COLOUR_GAIN.x;
    if (l > CAM_COLOUR_L.z) {
        g = CAM_COLOUR_GAIN.z;
    } else if (l > CAM_COLOUR_L.y) {
        g = mix(CAM_COLOUR_GAIN.y, CAM_COLOUR_GAIN.z, (l - CAM_COLOUR_L.y) / (CAM_COLOUR_L.z - CAM_COLOUR_L.y));
    } else if (l > CAM_COLOUR_L.x) {
        g = mix(CAM_COLOUR_GAIN.x, CAM_COLOUR_GAIN.y, (l - CAM_COLOUR_L.x) / (CAM_COLOUR_L.y - CAM_COLOUR_L.x));
    }
    let q = ch / CAM_COLOUR_C_SOFT;
    let v = 1.0 / (1.0 + q * q);
    var n = 1.0;
    if (CAM_COLOUR_C_NEUTRAL > CAM_COLOUR_C_NEUTRAL_LO) {
        n = smoothstep(CAM_COLOUR_C_NEUTRAL_LO, CAM_COLOUR_C_NEUTRAL, ch);
    }
    let k = 1.0 + (g - 1.0) * v * n;
    return cam_gamut(max(cam_oklab_inv(vec3<f32>(l, lab.yz * k)), vec3<f32>(0.0)));
}

/// (`--camera-curve`; CPU reference camera_curve.rs `render`) one display tone curve on the
/// display's Oklab lightness L: f(L) = L + w.x t(L) + w.y h(L) + w.z m(L) (`CAM_CURVE_W`), with
/// t = L (1 - L / at.x)^2 under at.x (the toe), h = 4 u^2 (1 - u), u = (L - at.y) / (1 - at.y) over
/// at.y (the bright end), m = g(L) - (1 - L) g(0) - L g(1), g(x) = d exp(-(d / at.w)^2), d = x - at.z
/// (the mid-tones' slope, black and white kept), the terms
/// faded by the hour's day share (none at night); the linear
/// light scaled by (f(L) / L)^3 (Oklab L, a, b alike: hue and saturation kept, a grey stays grey);
/// a colour lifted past the display's top desaturated toward its luminance until it fits (CPU
/// `fit_display`), a colour inside left as it is.
fn cam_curve(c0: vec3<f32>) -> vec3<f32> {
    let x = max(c0, vec3<f32>(0.0));
    let l = clamp(cam_oklab(x).x, 0.0, 1.0);
    if (!(l > 1e-6)) {
        return x;
    }
    var t = 0.0;
    if (l < CAM_CURVE_AT.x) {
        let q = 1.0 - l / CAM_CURVE_AT.x;
        t = l * q * q;
    }
    let u = clamp((l - CAM_CURVE_AT.y) / (1.0 - CAM_CURVE_AT.y), 0.0, 1.0);
    let h = 4.0 * u * u * (1.0 - u);
    // the mid-tones' term less its straight line between black and white (black and white stay put)
    let d = l - CAM_CURVE_AT.z;
    let e = d / CAM_CURVE_AT.w;
    let d0 = -CAM_CURVE_AT.z;
    let e0 = d0 / CAM_CURVE_AT.w;
    let d1 = 1.0 - CAM_CURVE_AT.z;
    let e1 = d1 / CAM_CURVE_AT.w;
    let m = d * exp(-e * e) - (1.0 - l) * d0 * exp(-e0 * e0) - l * d1 * exp(-e1 * e1);
    // the hour's day share (cine_post.rs `day_share` of the sun's altitude, -9 .. +2 deg): none at night
    let alt = degrees(asin(clamp(look.sun.y, -1.0, 1.0)));
    let dt = clamp((alt + 9.0) / 11.0, 0.0, 1.0);
    let day = dt * dt * (3.0 - 2.0 * dt);
    let f = clamp(l + day * (CAM_CURVE_W.x * t + CAM_CURVE_W.y * h + CAM_CURVE_W.z * m), 0.0, 1.0);
    let r = f / l;
    let o = x * (r * r * r);
    let mx = max(o.r, max(o.g, o.b));
    if (!(mx > 1.0)) {
        return o;
    }
    // lifted past the display's top: desaturated toward its own luminance until it fits
    let y = dot(o, CAM_LW);
    if (y >= 1.0) {
        return vec3<f32>(1.0);
    }
    let k = (1.0 - y) / (mx - y);
    return clamp(vec3<f32>(y) + (o - vec3<f32>(y)) * k, vec3<f32>(0.0), vec3<f32>(1.0));
}

/// (`--camera-hue`, `SF_CAM_HUE`; CPU reference cine_post.rs `hue_tone`) the
/// filmic curve on the luminance alone: a grey of the colour's luminance through
/// `cam_agx` (so greys land where they did), the colour scaled by the display
/// over the scene luminance (its chromaticity kept: the per-channel curve
/// multiplied a shade's log chroma by about 1.8 two stops under grey), over
/// `CAM_HUE_EV.x` EV its Oklab chroma faded to none at `.y` (its hue kept), then
/// the display gamut's soft edge (`cam_gamut`), never a channel clipped alone.
fn cam_hue_tone(x0: vec3<f32>) -> vec3<f32> {
    let x = max(x0, vec3<f32>(0.0));
    let y = dot(x, CAM_LW);
    if (!(y > 1e-10)) {
        return vec3<f32>(0.0);
    }
    let yd = dot(cam_agx(vec3<f32>(y)), CAM_LW);
    var d = x * (yd / y);
    let ev = log2(y / 0.18);
    if (ev > CAM_HUE_EV.x) {
        let k = 1.0 - smoothstep(CAM_HUE_EV.x, CAM_HUE_EV.y, ev);
        let lab = cam_oklab(d);
        d = cam_oklab_inv(vec3<f32>(lab.x, lab.yz * k));
    }
    return cam_gamut(d);
}

/// (`--photo-tonemap`, `SF_PHOTO_TONEMAP`) Strictly monotonic photographic filmic log-EV
/// response pivoted about middle grey (0 EV) in the AgX inset space:
/// - balanced sunlit key (`+0.08 EV`) keeps midday & golden-hour midtones cleanly placed without
///   golden-hour overshoot or cloud clipping;
/// - rich shadow-to-mid slope (`1.62`) down to `-3.05 EV` eases smoothly into a velvety
///   non-crushing toe (`0.48`), anchoring crevices (`p01 ~ 5-10`) without crushing close-up shadows;
/// - clean airy mid-to-highlight shoulder (`1.03` easing above `0.0 EV`) lets bright sunlit
///   concrete/curbs shine up to `215-246` while keeping puffy clouds silky and unclipped.
fn cam_photo_tone_log(u: vec3<f32>) -> vec3<f32> {
    let ue = u + vec3<f32>(0.08);
    let xt = (ue - vec3<f32>(-3.05)) / 0.46;
    let sp_t = max(xt, vec3<f32>(0.0)) + log(vec3<f32>(1.0) + exp(-abs(xt)));
    // (1.62 - 0.48) * 0.46 * softplus(3.05 / 0.46) = 3.477691536
    var z = 0.48 * ue + (1.62 - 0.48) * 0.46 * sp_t - vec3<f32>(3.477691536);
    let xh = ue / 0.85;
    let sp_h = max(xh, vec3<f32>(0.0)) + log(vec3<f32>(1.0) + exp(-abs(xh)));
    // (1.62 - 1.03) * 0.85 * softplus(0.0) = 0.347613311
    z = z - (1.62 - 1.03) * 0.85 * sp_h + vec3<f32>(0.347613311);
    return z;
}

/// (`--photo-tonemap`, `SF_PHOTO_TONEMAP`) Photographic AgX display transform with calibrated
/// CIE xy chromaticity inset & primary rotation, smooth filmic log-sigmoid (`cam_photo_tone_log`),
/// restrained outset, neutral-preserving Oklab print-emulsion calibration (cerulean sky blue
/// and natural earthy green chroma restraint in overcast/shaded turf without shifting foliage
/// hue or distorting skin, brick, golden light, or neutrals), and soft Rec. 709 gamut mapping.
fn cam_photo_agx(x0: vec3<f32>) -> vec3<f32> {
    // Column-major Rec. 709 -> inset working space (CIE xy inset (0.20, 0.18, 0.22),
    // primary rotation (+1.5, +0.5, -2.0) deg; every row sums to 1.0, every entry > 0).
    let m_in = mat3x3<f32>(
        vec3<f32>(0.891679603, 0.053841243, 0.039286645),
        vec3<f32>(0.058220129, 0.837361637, 0.068521677),
        vec3<f32>(0.050100268, 0.108797121, 0.892191678),
    );
    // Column-major restrained outset back to Rec. 709 (inverse of unrotated (0.17, 0.16, 0.18)
    // inset; every row sums to 1.0 for exact achromatic preservation).
    let m_out = mat3x3<f32>(
        vec3<f32>(1.161590292, -0.043420590, -0.043420590),
        vec3<f32>(-0.074695395, 1.130315487, -0.074695395),
        vec3<f32>(-0.086894897, -0.086894897, 1.118115985),
    );
    var v = m_in * max(x0, vec3<f32>(0.0));
    let g = log2(0.18);
    v = vec3<f32>(g) + cam_photo_tone_log(log2(max(v, vec3<f32>(1e-10))) - vec3<f32>(g));
    v = clamp(v, vec3<f32>(CAM_AGX_LO), vec3<f32>(CAM_AGX_HI));
    v = (v - vec3<f32>(CAM_AGX_LO)) / (CAM_AGX_HI - CAM_AGX_LO);
    let v2 = v * v;
    let v4 = v2 * v2;
    v = clamp(15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - vec3<f32>(0.00232), vec3<f32>(0.0), vec3<f32>(1.0));
    let l = dot(v, CAM_LW);
    v = pow(clamp(vec3<f32>(l) + (v - vec3<f32>(l)) * 1.07, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
    var out = clamp(m_out * v, vec3<f32>(0.0), vec3<f32>(1.0));
    // Smooth, neutral-preserving print-emulsion calibration in Oklab:
    // - rotates digital periwinkle sky (~258 deg) gently toward cerulean (~240-242 deg) and
    //   maintains clear upper-sky cerulean chroma without lavender overcast tint;
    // - applies zero hue shift to foliage while restraining excess per-channel shadow/overcast
    //   kelly-green chroma (`0.67` in darker overcast/shadow turf -> `0.87` on sunlit grass) and
    //   preserving sunlit warm yellow-green tips and golden-hour warmth while gently moderating
    //   deep-shadow chroma (`0.90` below L=0.40), leaving skin, brick, and neutrals untouched.
    let lab = cam_oklab(out);
    let chroma = length(lab.yz);
    if (chroma > 1e-5) {
        let uab = lab.yz / chroma;
        let d_sky = acos(clamp(dot(uab, vec2<f32>(-0.20791169, -0.97814760)), -1.0, 1.0));
        let w_sky = (1.0 - smoothstep(0.0, 0.76794487, d_sky)) * smoothstep(0.35, 0.62, lab.x);
        let d_grn = acos(clamp(dot(uab, vec2<f32>(-0.71933980, 0.69465837)), -1.0, 1.0));
        let w_grn = (1.0 - smoothstep(0.0, 0.73303829, d_grn)) * smoothstep(0.06, 0.20, lab.x) * (1.0 - smoothstep(0.68, 0.86, lab.x));
        let dtheta = -0.10471976 * w_sky;
        let grn_c = mix(0.65, 0.87, smoothstep(0.32, 0.56, lab.x));
        let shd_c = mix(0.90, 1.0, smoothstep(0.16, 0.40, lab.x));
        let c_scale = (1.0 + 0.18 * w_sky * smoothstep(0.48, 0.76, lab.x)) * (1.0 + (grn_c - 1.0) * w_grn) * shd_c;
        let cs = cos(dtheta);
        let sn = sin(dtheta);
        let ab2 = vec2<f32>(lab.y * cs - lab.z * sn, lab.y * sn + lab.z * cs) * c_scale;
        out = cam_oklab_inv(vec3<f32>(lab.x, ab2));
    }
    return cam_gamut(out);
}

/// The local exposure's gain at a pixel of log2 luminance `lx` (exposed by the
/// hour's exposure, the grid's units). The base luminance round it (the
/// bilateral grid sliced at its own luminance, blended with the wider blur of
/// the grid's columns) is compressed under middle grey by the meter's
/// `k_shadow`, and over the highlights' knee (`cam3.w`) by its `k_high` (1 when
/// the frame's range fits the display: then the base keeps its contrast; over
/// 1 at night when the brightest sources fall short); the pixel's detail against the edge-aware
/// base alone (the grid's slice: only neighbours within about 1.5 EV of it,
/// so an edge's other side takes no part) is raised by `cam3.z`, rolled off
/// past `CAM_DETAIL_SPAN` so a step is not doubled. A print's local contrast:
/// texture, mortar lines and a crevice's dark read, the blacks are not lifted.
fn cam_local(pos: vec2<f32>, dims: vec2<f32>, lx: f32) -> f32 {
    let gd = vec3<f32>(textureDimensions(cam_grid));
    let span = CAM_GRID_HI - CAM_GRID_LO;
    let gz = clamp((lx - CAM_GRID_LO) / span, 0.0, 1.0);
    let uv = pos / (f32(CAM_CELL_PX) * gd.xy);
    var g = textureSampleLevel(cam_grid, ph_lin, vec3<f32>(uv, gz), 0.0);
    if (SF_CINEMATIC_SHADERS && dims.y > 1440.0) {
        // Keep bilateral local-exposure angular support consistent at 4K (`CAM_CELL_PX = 32`
        // doubles the grid cells along each axis, otherwise halving the spatial blur width).
        let step_uv = vec2<f32>(dims.y / 1080.0 - 1.0) / max(gd.xy, vec2<f32>(1.0));
        let g_r = textureSampleLevel(cam_grid, ph_lin, vec3<f32>(uv + vec2<f32>(step_uv.x, 0.0), gz), 0.0);
        let g_l = textureSampleLevel(cam_grid, ph_lin, vec3<f32>(uv - vec2<f32>(step_uv.x, 0.0), gz), 0.0);
        let g_u = textureSampleLevel(cam_grid, ph_lin, vec3<f32>(uv + vec2<f32>(0.0, step_uv.y), gz), 0.0);
        let g_d = textureSampleLevel(cam_grid, ph_lin, vec3<f32>(uv - vec2<f32>(0.0, step_uv.y), gz), 0.0);
        g = g * 0.4 + (g_r + g_l + g_u + g_d) * 0.15;
    }
    let blur = select(gz, g.z / max(g.w, 1e-6), g.w > 1e-4);
    let bil = select(blur, g.x / max(g.y, 1e-6), g.y > 1e-5);
    let support = smoothstep(0.004, 0.06, g.y);
    let bn = mix(blur, bil, CAM_BILATERAL_SHARE * support);
    let base = CAM_GRID_LO + bn * span + log2(max(cam_state.gain, 1e-6));
    var rb = base - log2(0.18);
    let knee = cine.cam3.w;
    var shift = 0.0;
    if (SF_CAM_SUNLIT) {
        shift = cam_recovery(skyu.bloom_w2.x, cam_state.held, cam_state.outdoor_held, rb,
            select(0., cine.grade.w, SF_PHOTO_TONEMAP));
        rb += shift;
    }
    let sun_give = shift;
    if (rb < 0.0) {
        shift = shift + rb * (clamp(cam_state.k_shadow, 0.0, 1.0) - 1.0);
    } else if (rb > knee) {
        // (an expansion, over 1, is the pixel's own: `cam_push`)
        shift = shift + (rb - knee) * (clamp(cam_state.k_high, 0.0, 1.0) - 1.0);
    }
    let d = (gz - bil) * span * support;
    let ds = d / sqrt(1.0 + (d / CAM_DETAIL_SPAN) * (d / CAM_DETAIL_SPAN));
    var det_boost = cine.cam3.z - 1.0;
    if (SF_PHOTO_TONEMAP && cine.grade.w > 0.001) {
        let pw = clamp(cine.grade.w, 0.0, 1.0);
        let px_ev = lx + log2(max(cam_state.gain, 1e-6)) - log2(0.18) + sun_give;
        let ov_w = smoothstep(0.30, 0.85, clamp(look.wx.x, 0.0, 1.0)) * pw;
        if (ov_w > 0.001) {
            // Re-anchor strictly localized deep overcast contact crevices (`px_ev < -1.35 EV`,
            // drain throats, pole collars, curb toes, shrub root cavities) to `p01 ~ 11-13,
            // p05 ~ 33-36, Crush <= 0.35%` without re-crushing warm mulch (`rb >= -1.00 EV`),
            // while giving overcast daylight & marine-layer sky crisp highlight airiness.
// sf:PALACE_LAGOON+
            // Large areas of shade in the reflected arcade are not crevices.
            let pre_contact = shift;
// sf:end
            if (rb < -1.00) {
                shift = shift - 0.40 * ov_w * min(-1.00 - rb, 1.35) * smoothstep(-5.05, -3.15, rb);
            }
            if (px_ev < -1.35) {
                shift = shift - 0.44 * ov_w * min(-1.35 - px_ev, 1.35) * smoothstep(-5.05, -3.25, px_ev);
            }
// sf:PALACE_LAGOON+
            shift = mix(shift, pre_contact, 0.56 * palace_day());
// sf:end
            shift = shift + 0.16 * ov_w * smoothstep(0.20, 1.35, rb) + 0.15 * ov_w * smoothstep(1.15, 2.20, rb);
        }
        let clear_w = 1.0 - smoothstep(0.25, 0.75, clamp(look.wx.x, 0.0, 1.0));
        var shade_dom = 0.0;
        if (cam_state.init > 0.5 && clear_w > 0.001) {
            let mean_exp = cam_state.mean + log2(max(cam_state.gain, 1e-6)) - log2(0.18);
            if (mean_exp == mean_exp) {
                shade_dom = (1.0 - smoothstep(-1.15, -0.55, mean_exp)) * clear_w * pw;
            }
        }
        if (shade_dom > 0.001) {
            // On clear shade-dominated close-ups (`mean_exp < -0.55 EV`), keep shaded mid-grass
            // velvety deep (`rb ~ -1.2..-2.4 EV`), cushion deep root crevices (`Crush <= 1.45%`),
            // ease negative micro-detail spikes, and give sunlit curb/street strips (`rb > -0.85 EV`)
            // clean headroom (`p95 ~ 214-220`) without blowing extreme peaks.
            let mid_band = smoothstep(-0.55, -1.20, rb) * smoothstep(-2.85, -1.90, rb);
            shift = shift - 0.22 * shade_dom * mid_band;
            shift = shift + 0.42 * shade_dom * (1.0 - smoothstep(-4.60, -2.45, min(rb + ds, px_ev)));
            shift = shift + 0.26 * shade_dom * smoothstep(-0.85, 0.35, rb) * (1.0 - 0.78 * smoothstep(0.55, 1.55, rb));
            if (ds < 0.0) {
                det_boost = det_boost * (1.0 - 0.62 * shade_dom * (1.0 - smoothstep(-3.60, -1.80, rb)));
            }
        }
        let sunlit_w = clear_w * (1.0 - shade_dom) * pw;
        if (sunlit_w > 0.001) {
            // On clear high-sun frames (`sun_alt > ~35 deg`), gently open midday cast-shadow
            // floors (`p05 ~ 19-21`) while keeping localized deep crevices anchored at `p01 ~ 9-10,
            // Crush <= 0.25%` and preserving sunlit grass & concrete clarity (`p50 ~ 130-136`).
            let high_sun = smoothstep(0.45, 0.70, look.sun.y) * sunlit_w;
            if (high_sun > 0.001) {
                if (rb < -1.80) {
                    shift = shift + 0.06 * high_sun * smoothstep(-4.10, -3.15, rb) * (1.0 - smoothstep(-2.45, -1.80, rb));
                }
                if (rb < -2.25) {
                    shift = shift - 0.10 * high_sun * min(-2.25 - rb, 1.50) * smoothstep(-5.45, -3.95, rb);
                }
                if (px_ev < -2.95) {
                    shift = shift - 0.22 * high_sun * min(-2.95 - px_ev, 1.35) * smoothstep(-5.45, -4.05, px_ev);
                }
                shift = shift + 0.16 * high_sun * smoothstep(-0.70, 0.50, rb) + 0.07 * high_sun * smoothstep(0.65, 1.85, rb);
            }
            // On clear golden-hour frames (`sun_alt ~ 12..26 deg`), keep warm hillside shadows
            // open (`p05 ~ 26-28`) while `photo_tonemap_terms` eases grazing micro-sharpening.
            let golden_w = smoothstep(0.052, 0.208, look.sun.y) * (1.0 - smoothstep(0.438, 0.643, look.sun.y)) * sunlit_w;
            if (golden_w > 0.001) {
                shift = shift + 0.24 * golden_w * (1.0 - smoothstep(-2.50, -0.95, rb));
            }
        }
    }
    return exp2(shift + det_boost * ds);
}

/// (night) the highlights pushed: when even the frame's brightest sources fall
/// short of `cam4.y` the meter's `k_high` is over 1 and a pixel's own exposed
/// luminance over the knee (`cam3.w`) is expanded by it, as a pushed stock's
/// steeper curve: a lamp's core, its glare and a lit window's glint burn toward
/// white while everything under the knee keeps its level. On the pixel, not the
/// local base: a lamp a few pixels across is detail to the bilateral grid.
fn cam_push(x: vec3<f32>) -> vec3<f32> {
    // (`--photo-tonemap`: a wider push, not under `--photoreal`, which takes precedence)
    let k = clamp(cam_state.k_high, 1.0, select(2.0, 2.6, SF_PHOTO_TONEMAP && !SF_PHOTOREAL));
    // (`--air-lens`) over the push's own knee (`cam9.z`: by day under the local exposure's);
    // (`--photo-tonemap`) over a photographic highlight push knee (`0.65 EV` on sunlit/overcast
    // frames, sliding to `-0.94 EV` on clear shade-dominated close-ups so sunlit curbs/streets
    // shine cleanly while shaded foreground grass stays untouched).
    var kp = select(cine.cam3.w, cine.cam9.z, SF_AIR_LENS);
    if (SF_PHOTO_TONEMAP && !SF_AIR_LENS && cine.grade.w > 0.001) {
        let pw = clamp(cine.grade.w, 0.0, 1.0);
// sf:DAYLIGHT_HIGHLIGHTS-
        var shade_dom = 0.0;
        if (cam_state.init > 0.5) {
            let mean_exp = cam_state.mean + log2(max(cam_state.gain, 1e-6)) - log2(0.18);
            if (mean_exp == mean_exp) {
                let clear_w = 1.0 - smoothstep(0.25, 0.75, clamp(look.wx.x, 0.0, 1.0));
                shade_dom = (1.0 - smoothstep(-1.15, -0.55, mean_exp)) * clear_w * pw;
            }
        }
        let photo_kp = mix(0.65, -0.94, shade_dom);
// sf:DAYLIGHT_HIGHLIGHTS+
        // Keep a diffuse middle-grey surface out of highlight expansion
        // when the camera turns from a bright street into a shaded court.
        let photo_kp = 0.65;
// sf:end
        kp = mix(kp, photo_kp, pw);
    }
    let u = log2(max(dot(x, CAM_LW), 1e-12) / 0.18) - kp;
    if (k <= 1.0 || u <= 0.0) {
        return x;
    }
    return x * exp2(u * (k - 1.0));
}

/// A robust contrast-adaptive sharpen of the resolved frame's luminance (after
/// AMD's RCAS): on the luminance range-compressed at the exposure (`l / (1 +
/// l)`), a negative lobe over the four neighbours as strong as it can be
/// without taking the pixel past its neighbourhood's range (no clipping, no
/// ringing on a silhouette, no halo on a lamp), `CAM_SHARPEN` of RCAS's limit,
/// halved where the pixel stands out of its neighbours as noise does, and off
/// in a flat gradient (`CAM_SHARPEN_GATE`: a clear sky's or a wall's faint
/// noise is not raised); the colour keeps its chromaticity, only its luminance
/// moves. Restores the detail the temporal resolve's history blend softens.
/// (`--camera-sharpen`) and on top an unsharp mask of the 3 x 3 neighbourhood
/// (`cam5.y` of the pixel's difference from its binomial blur, the four diagonal
/// neighbours read as well), held inside the 3 x 3 range widened by
/// `CAM_SHARPEN_OVERSHOOT` of it, gated and halved on noise as the lobe is.
fn cam_sharpen(p: vec2<i32>, c: vec3<f32>, e: f32, strength: f32) -> vec3<f32> {
    let dims = vec2<i32>(textureDimensions(hdr));
    let lc0 = dot(c, CAM_LW) * e;
    let ec = lc0 / (1.0 + lc0);
    var n = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    let o = array<vec2<i32>, 4>(vec2<i32>(0, -1), vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, 1));
    var mn4 = 1.0;
    var mx4 = 0.0;
    var gradient = vec2f(0.);
    var sum = 0.0;
    for (var k = 0; k < 4; k = k + 1) {
        let v = max(textureLoad(hdr, clamp(p + o[k], vec2<i32>(0), dims - 1), 0).rgb, vec3<f32>(0.0));
        let l0 = dot(v, CAM_LW) * e;
        let l = select(l0 / (1.0 + l0), ec, l0 != l0);
        mn4 = min(mn4, l);
        mx4 = max(mx4, l);
        gradient += vec2f(o[k]) * l;
        sum = sum + l;
    }
    let mn = min(mn4, ec);
    let mx = max(mx4, ec);
    // RCAS's lobe: the strongest negative weight that keeps the result inside [mn, mx].
    let hit_min = mn / max(4.0 * mx4, 1e-6);
    let hit_max = (1.0 - mx) / min(4.0 * mn4 - 4.0, -1e-6);
    // its noise term: a pixel unlike the mean of its neighbours by its range's whole width.
    let nz = 1.0 - 0.5 * clamp(abs(0.25 * sum - ec) / max(mx - mn, 1e-6), 0.0, 1.0);
    let gate = smoothstep(CAM_SHARPEN_GATE.x, CAM_SHARPEN_GATE.y, (mx - mn) / max(mx, 1e-5))
        * edge_sharpen_weight(gradient, mx - mn);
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
        var blur = (4.0 * ec + 2.0 * sum + dsum) / 16.0;
        if (SF_CINEMATIC_SHADERS && dims.y > 1440) {
            // At 4K, mix a mild 2-px cross micro-clarity term into the unsharp blur while
            // clamping strictly inside the native 3x3 envelope (zero ringing or edge halos).
            var sum2 = 0.0;
            for (var k = 0; k < 4; k = k + 1) {
                let v = max(textureLoad(hdr, clamp(p + o[k] * 2, vec2<i32>(0), dims - 1), 0).rgb, vec3<f32>(0.0));
                let l0 = dot(v, CAM_LW) * e;
                let l = select(l0 / (1.0 + l0), ec, l0 != l0);
                sum2 = sum2 + l;
            }
            blur = mix(blur, 0.5 * ec + 0.125 * sum2, 0.35);
        }
        var ov = CAM_SHARPEN_OVERSHOOT * (mx9 - mn9);
        var amt = cine.cam5.y * nz * gate;
        if (SF_AIR_LENS) {
            // (`--air-lens`) no band and no overshoot across a silhouette (`CAM_AIR_SHARPEN_EDGE`):
            // texture keeps the band's gain, a dark shape on the sky takes no ring.
            amt = amt * (1.0 - smoothstep(CAM_AIR_SHARPEN_EDGE.x, CAM_AIR_SHARPEN_EDGE.y, (mx9 - mn9) / max(mx9, 1e-5)));
            ov = 0.0;
        }
        if (SF_PHOTO_TONEMAP && cine.grade.w > 0.001) {
            // (`--photo-tonemap`) eliminate overshoot halos while keeping natural photographic
            // blade and architectural definition without digital sharpening crunch.
            let pw = clamp(cine.grade.w, 0.0, 1.0);
            let edge_c = smoothstep(0.14, 0.42, (mx9 - mn9) / max(mx9, 1e-5));
            amt = amt * (1.0 - 0.36 * pw * edge_c);
            ov = ov * (1.0 - pw);
        }
        ls = clamp(ls + amt * (ec - blur), max(mn9 - ov, 0.0), min(mx9 + ov, 0.999));
    }
    let resolved = edge_luma(hdr, p, dims, e, gradient, mn, mx, ec, ls);
    let ratio = (resolved / (1.0 - resolved)) / max(lc0, 1e-9);
    return c * select(1.0, clamp(ratio, 0.5, 2.0), lc0 > 1e-9);
}

/// The frame through the camera's lens: its lateral colour (`cam2.w` px of a
/// 1080-line frame, red against blue at the corner, red outward and blue
/// inward as the square of the radius; three taps a side across each colour's
/// band, so the fringe is a soft spectrum, not a doubled edge).
/// (`--anamorphic-lens`) horizontal-dominant cylindrical dispersion plus ultra-subtle
/// lateral chromatic micro-fringing strictly in the outer 15% corners on high-contrast
/// silhouettes (zero center softness, zero flat-sky bleed).
fn cam_lens(pos: vec2<f32>, dims: vec2<f32>, c: vec3<f32>) -> vec3<f32> {
    let ca = cine.cam2.w * dims.y / 1080.0;
    if (!(ca > 0.0)) {
        return c;
    }
    let half = 0.5 * dims;
    let pc = pos - half;
    if (SF_CAM_ANAMORPHIC) {
        let px = dims.y / 1080.0;
        let pc_ca = pc * ANAM_CA_ANISO;
        let k = 0.5 * ca * length(pc) / dot(half, half);
        let r_norm = length(pc / max(half, vec2<f32>(1.0)));
        // Outer 15% corner envelope (sqrt(2) ~= 1.414; 0 across the inner 85% of the frame).
        let corner_env = smoothstep(1.06, 1.40, r_norm);
        var r = 0.0;
        var b = 0.0;
        var s_out = vec3<f32>(0.0);
        var s_in = vec3<f32>(0.0);
        for (var i = 0; i < 3; i = i + 1) {
            let f = 0.5 + 0.5 * f32(i);
            let wt = select(0.25, 0.5, i == 1);
            let tap_out = textureSampleLevel(hdr, ph_lin, clamp((pos + pc_ca * k * f) / dims, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
            let tap_in = textureSampleLevel(hdr, ph_lin, clamp((pos - pc_ca * k * f) / dims, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
            r = r + wt * tap_out.r;
            b = b + wt * tap_in.b;
            if (i == 2) {
                s_out = max(tap_out, vec3<f32>(0.0));
                s_in = max(tap_in, vec3<f32>(0.0));
            }
        }
        var out = vec3<f32>(r, c.g, b);
        if (corner_env > 0.001) {
            let lo = dot(s_out, CAM_LW);
            let li = dot(s_in, CAM_LW);
            let contrast = abs(lo - li) / max(max(lo, li), 1e-4);
            let sil_gate = smoothstep(0.36, 0.78, contrast) * corner_env;
            if (sil_gate > 0.001) {
                let dir_c = pc / max(length(pc), 1.0);
                let shift = dir_c * vec2<f32>(0.95, 0.42) * px * sil_gate;
                let r_c = textureSampleLevel(hdr, ph_lin, clamp((pos + shift) / dims, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).r;
                let b_c = textureSampleLevel(hdr, ph_lin, clamp((pos - shift) / dims, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).b;
                out = mix(out, vec3<f32>(r_c, c.g, b_c), 0.55 * sil_gate);
            }
        }
        return out;
    }
    let k = 0.5 * ca * length(pc) / dot(half, half);
    var r = 0.0;
    var b = 0.0;
    for (var i = 0; i < 3; i = i + 1) {
        let f = 0.5 + 0.5 * f32(i);
        let wt = select(0.25, 0.5, i == 1);
        r = r + wt * textureSampleLevel(hdr, ph_lin, (pos + pc * k * f) / dims, 0.0).r;
        b = b + wt * textureSampleLevel(hdr, ph_lin, (pos - pc * k * f) / dims, 0.0).b;
    }
    return vec3<f32>(r, c.g, b);
}

/// The blur circle's diameter (px of this frame) of a pixel whose resolved
/// alpha is `a` (2 + its distance in metres, the sky 65504; under 2: no
/// distance, no blur): a lens on a `CAM_SENSOR_MM` sensor whose focal length the
/// frame's vertical field gives, at f-number `cam4.w`, focused at the meter's
/// `focus` (dioptres): (f^2 / N) |1/S - 1/D| on the sensor.
fn cam_coc(a: f32, dims: vec2<f32>) -> f32 {
    // (eo-app --clip, `focus_m` / `f_number`) the clip's own lens: the thin lens focused at
    // `cine.bloom.z` dioptres at f-number `-cine.bloom.w`, the frame 36 mm wide (photo mode's
    // reckoning of focal lengths), at most 14 px across on a 1080-line frame.
    if (cine.bloom.w < 0.0) {
        if (!(a >= 2.0)) {
            return 0.0;
        }
        let dioptres = select(1.0 / max(a - 2.0, 0.05), 0.0, a > 60000.0);
        let high_mm = 36.0 * dims.y / dims.x;
        let lens_mm = 0.5 * high_mm / max(skyu.cluster.z, 1e-3);
        let px = lens_mm * lens_mm / -cine.bloom.w * 0.001 / high_mm * dims.y * abs(dioptres - cine.bloom.z);
        return min(px, 14.0 * dims.y / 1080.0);
    }
    // sf:PORTRAIT_DOF+
    // (`--npc-hero`) the portrait focus: on the nearest hero's eyes (`cine.bloom.z`, dioptres)
    // at its f-number (`cine.bloom.w`), the head and its plane held sharp (no blur within a
    // band of 14 % of the distance, 0.2 m or more) while the walls behind soften, at most 11 px.
    if (cine.bloom.z > 0.0 && cine.bloom.w > 0.0) {
        if (!(a >= 2.0)) {
            return 0.0;
        }
        let pdd = select(1.0 / max(a - 2.0, 0.05), 0.0, a > 60000.0);
        let pf_mm = 0.5 * CAM_SENSOR_MM / max(skyu.cluster.z, 1e-3);
        let p_px = pf_mm * pf_mm / cine.bloom.w * 0.001 / CAM_SENSOR_MM * dims.y;
        let focus_m = 1.0 / max(cine.bloom.z, 1e-4);
        let deadzone_d = max(0.20, focus_m * 0.14) / max(focus_m * focus_m, 0.25);
        let excess_d = max(abs(pdd - cine.bloom.z) - deadzone_d, 0.0);
        return min(p_px * excess_d, min(CAM_DOF_MAX_PX, 11.0) * dims.y / 1080.0);
    }
    // sf:end
    if (!(a >= 2.0) || !(cine.cam4.w > 0.0) || cam_state.focus_ok < 0.5) {
        return 0.0;
    }
    let dd = select(1.0 / max(a - 2.0, 0.05), 0.0, a > 60000.0);
    let f_mm = 0.5 * CAM_SENSOR_MM / max(skyu.cluster.z, 1e-3);
    let px_per_dioptre = f_mm * f_mm / cine.cam4.w * 0.001 / CAM_SENSOR_MM * dims.y;
    return min(px_per_dioptre * abs(dd - cam_state.focus), CAM_DOF_MAX_PX * dims.y / 1080.0);
}

/// The depth of field at a pixel whose blur circle is `coc0` px across: a
/// gather over `CAM_DOF_TAPS` taps on a Vogel disc of its radius, each tap
/// counted where its own circle reaches this pixel (scatter as gather), one
/// farther than the pixel only as far as the pixel's own circle (a sharp
/// background does not bleed into a blurred foreground's edge), in the scene's
/// linear light (a bright point keeps its energy).
fn cam_dof(pos: vec2<f32>, dims: vec2<f32>, c0: vec3<f32>, a0: f32, coc0: f32) -> vec3<f32> {
    let r0 = 0.5 * coc0;
    let dmax = vec2<i32>(dims) - vec2<i32>(1);
    var acc = c0;
    var wsum = 1.0;
    for (var i = 0; i < CAM_DOF_TAPS; i = i + 1) {
        let rr = r0 * sqrt((f32(i) + 0.5) / f32(CAM_DOF_TAPS));
        let th = f32(i) * 2.3999632;
// sf:ANAMORPHIC+
        let q = pos + vec2f(0.625 * cos(th), sin(th)) * rr;
// sf:ANAMORPHIC-
        let q = pos + vec2<f32>(cos(th), sin(th)) * rr;
// sf:end
        let a = textureLoad(hdr, clamp(vec2<i32>(q), vec2<i32>(0), dmax), 0).a;
        var rt = 0.5 * cam_coc(a, dims);
        if (a > a0) {
            rt = min(rt, r0);
        }
        let w = smoothstep(rr - 0.5, rr + 0.5, rt);
        acc = acc + max(textureSampleLevel(hdr, ph_lin, q / dims, 0.0).rgb, vec3<f32>(0.0)) * w;
        wsum = wsum + w;
    }
    return acc / wsum;
}

/// A hexagon's signed distance (apothem `r`), turned by `rot` (cos, sin).
fn cam_hex(p0: vec2<f32>, r: f32, rot: vec2<f32>) -> f32 {
    let p = abs(vec2<f32>(rot.x * p0.x + rot.y * p0.y, -rot.y * p0.x + rot.x * p0.y));
    return max(dot(p, vec2<f32>(0.8660254, 0.5)), p.y) - r;
}

/// The sun's glare, exposed units, added before the curve, all scaled by the
/// sun's measured energy over its disc (`cam_state.sun_e`: nothing when it is
/// hidden by a building or a deck, a little when it shows through haze):
/// - the veiling glare (`cam4.z` at its core): the lens's scatter round the
///   source, a hot core over the disc and a long skirt falling as about 1/r^2
///   over the frame, so a wall beside the sun loses contrast toward it;
/// - a six-ray starburst (three aperture blades' diffraction), soft and short,
///   only once the disc is many stops over white;
/// - a line of ghosts (the lens's inter-reflections) through the frame's centre:
///   the aperture's hexagon, a faint body and a rim split by the coatings'
///   dispersion (blue inside, red outside), tracking the sun across the axis.
fn cam_flare(pos: vec2<f32>, dims: vec2<f32>) -> vec3<f32> {
    let le = log2(max(cam_state.sun_e, 1e-6));
    let s = smoothstep(CAM_FLARE_EV.x, CAM_FLARE_EV.y, le) * cine.cam2.y;
    if (s <= 0.0) {
        return vec3<f32>(0.0);
    }
    let spec_sky_flare = (u32(max(skyu.atmo_g.w, 0.0) + 0.5) & 32u) != 0u;
    var sun_dir = skyu.atmo.xyz;
    if (spec_sky_flare) {
        // Align flare core & diffraction starburst sub-pixel to the Bennett-refracted solar disc.
        let el_t = asin(clamp(sun_dir.y, -1.0, 1.0)) * 57.29578;
        let refr = 1.0 / tan((max(el_t, -1.5) + 7.31 / (max(el_t, -1.5) + 4.4)) * 0.0174533) / 60.0;
        let el_s = (el_t + refr) * 0.0174533;
        let sh = max(length(sun_dir.xz), 1e-6);
        sun_dir = vec3<f32>(sun_dir.x / sh * cos(el_s), sin(el_s), sun_dir.z / sh * cos(el_s));
    }
    let sc = skyu.vp * vec4<f32>(sun_dir, 0.0);
    if (sc.w <= 1e-6) {
        return vec3<f32>(0.0);
    }
    let suv = vec2<f32>(sc.x / sc.w * 0.5 + 0.5, 0.5 - sc.y / sc.w * 0.5);
    let sp = suv * dims;
    let px = dims.y / 1080.0;
    // the sun's colour (the key's chromaticity), unit luminance.
    let key = max(look.key.rgb, vec3<f32>(0.0));
    let col = mix(vec3<f32>(1.0), key / max(dot(key, CAM_LW), 1e-6), 0.6);
    let d = pos - sp;
    let r = length(d) / px;
    // the veiling glare: compact core and tighter skirt so nearby buildings stay crisp.
    let core = pow(1.0 + (r / 6.0) * (r / 6.0), -1.6);
    let skirt = 1.0 / (1.0 + (r / 18.0) * (r / 18.0));
    var out = (mix(col, vec3<f32>(1.0), 0.3 * core) * (1.2 * core) + col * (0.55 * skirt)) * cine.cam4.z;
    // the starburst: subtle three-blade diffraction rays, kept compact.
    let ss = smoothstep(CAM_FLARE_EV.x + 1.5, CAM_FLARE_EV.y + 1.0, le);
    if (spec_sky_flare) {
        // (`--spectral-sky`) Radiant character/street-level solar glare, backlit building-edge
        // light wrap, and fine aperture diffraction starburst + delicate ciliary shimmer, strictly
        // driven by unobstructed `sun_e` (auto-zeroes smoothly behind skyscrapers and thick clouds).
        let hi_fl = smoothstep(0.05, 0.26, look.sun.y);
        let blaze_core = pow(1.0 + (r / 11.5) * (r / 11.5), -1.55);
        let inner_wrap = 1.0 / (1.0 + (r / 38.0) * (r / 38.0));
        let wide_wrap = 1.0 / (1.0 + (r / 145.0) * (r / 145.0));
        let wrap_col = mix(col, vec3<f32>(1.0, 0.99, 0.96), 0.42 * hi_fl);
        out = (
            mix(wrap_col, vec3<f32>(1.0), 0.65 * blaze_core) * (2.6 * blaze_core)
            + wrap_col * (0.72 * inner_wrap + 0.22 * wide_wrap * (0.45 + 0.55 * hi_fl))
        ) * cine.cam4.z;
        let ss_spec = smoothstep(CAM_FLARE_EV.x + 0.7, CAM_FLARE_EV.y + 0.2, le);
        var star_maj = 0.0;
        var star_min = 0.0;
        for (var k = 0; k < 3; k = k + 1) {
            let ang = 0.29 + f32(k) * 1.0471976;
            let across = abs(dot(d, vec2<f32>(-sin(ang), cos(ang)))) / px;
            let w_m = 1.35 + 0.011 * r;
            star_maj = star_maj + exp(-(across * across) / (w_m * w_m));
            let ang2 = ang + 0.5235988;
            let across2 = abs(dot(d, vec2<f32>(-sin(ang2), cos(ang2)))) / px;
            let w_n = 1.15 + 0.014 * r;
            star_min = star_min + exp(-(across2 * across2) / (w_n * w_n));
        }
        let len_s = mix(155.0, 265.0, hi_fl) * (0.55 + 0.45 * ss_spec);
        let fall_maj = pow(1.0 + r / 18.0, -1.42) * (1.0 - smoothstep(0.28 * len_s, len_s, r));
        let fall_min = pow(1.0 + r / 14.0, -1.68) * (1.0 - smoothstep(0.22 * len_s, 0.72 * len_s, r));
        // Subtle wavelength shift along the diffraction ray tips (pure white core -> warm gold edge).
        let ray_col = mix(vec3<f32>(1.0), col * vec3<f32>(1.06, 0.98, 0.88), smoothstep(14.0, 120.0, r));
        let star_s = (star_maj * fall_maj * 1.35 + star_min * fall_min * 0.48) * (0.45 + 0.55 * hi_fl) * ss_spec;
        // Delicate ciliary corona micro-spokes (subtle radial sunlit shimmer around the blazing disc).
        let phi = atan2(d.y, d.x);
        let cil = 0.5 + 0.5 * sin(phi * 18.0 + 0.4) * cos(phi * 11.0 - 0.9);
        let cil_env = smoothstep(6.0, 18.0, r) * (1.0 - smoothstep(42.0, 118.0, r)) * pow(1.0 + r / 20.0, -1.35);
        out = out + ray_col * star_s + wrap_col * (cil * cil_env * 0.34 * hi_fl * ss_spec);
    } else {
// sf:ANAMORPHIC_FLARE+
    // sun_e measures the unobstructed fraction of the solar disc in HDR.
    if (!SF_CAM_ANAMORPHIC) {
        out += anamorphic_streak(d / px, mix(270.0, 930.0, ss), col, 1.1 * ss);
    }
// sf:ANAMORPHIC_FLARE-
    var star = 0.0;
    for (var k = 0; k < 3; k = k + 1) {
        let ang = 0.2618 + f32(k) * 1.0471976;
        let across = abs(dot(d, vec2<f32>(-sin(ang), cos(ang)))) / px;
        let w = 1.1 + 0.008 * r;
        star = star + exp(-(across * across) / (w * w));
    }
    let len = select(140.0, 42.0, SF_CAM_ANAMORPHIC) * (0.5 + 0.5 * ss);
    let fall = pow(1.0 + r / 6.0, -1.8) * (1.0 - smoothstep(0.3 * len, len, r));
    out = out + col * (star * fall * select(0.65, 0.16, SF_CAM_ANAMORPHIC) * ss);
// sf:end
    }
    // coated-prime ghosts kept very faint so artificial colored hexagon rings do not clutter the view.
    let axis = vec2<f32>(0.5) - suv;
    let rot = vec2<f32>(cos(0.2618), sin(0.2618));
    for (var i = 0; i < 6; i = i + 1) {
        var g = vec4<f32>(0.0);
        var tint = vec3<f32>(0.0);
        switch i {
            case 0: { g = vec4<f32>(0.62, 26.0, 0.07, 0.0); tint = vec3<f32>(1.0, 0.62, 0.30); }
            case 1: { g = vec4<f32>(1.22, 64.0, 0.030, 0.0); tint = vec3<f32>(0.45, 1.0, 0.72); }
            case 2: { g = vec4<f32>(1.48, 16.0, 0.08, 0.0); tint = vec3<f32>(0.85, 0.50, 1.0); }
            case 3: { g = vec4<f32>(1.80, 105.0, 0.016, 0.0); tint = vec3<f32>(1.0, 0.70, 0.40); }
            case 4: { g = vec4<f32>(2.20, 38.0, 0.045, 0.0); tint = vec3<f32>(0.50, 0.85, 1.0); }
            default: { g = vec4<f32>(-0.32, 12.0, 0.05, 0.0); tint = vec3<f32>(0.9, 0.55, 1.0); }
        }
        let gc = (suv + axis * g.x) * dims;
        let rad = g.y * px;
        if (SF_CAM_ANAMORPHIC) {
            // Filled translucent 1.90x vertical oval coated-lens ghosts (zero hollow O-rings).
            let q_ov = (pos - gc) * vec2<f32>(1.90, 1.0);
            let rn = length(q_ov) / max(rad, 1e-4);
            if (rn >= 1.20) { continue; }
            let ov_fill = cam_anam_oval_fill(rn);
            let disp_ov = mix(vec3<f32>(1.04, 0.98, 0.92), vec3<f32>(0.72, 0.90, 1.18), smoothstep(0.35, 1.05, rn));
            out = out + tint * (0.14 * g.z * select(1.0, CAM_FLARE_GHOST_GAIN, SF_CAM_FLARE) * ov_fill * disp_ov);
            continue;
        }
// sf:ANAMORPHIC_FLARE+
        let h = cam_hex((pos - gc) * vec2f(1.6, 1.0), rad, rot);
// sf:ANAMORPHIC_FLARE-
        let h = cam_hex(pos - gc, rad, rot);
// sf:end
        // Outside this hexagon the body is zero and the rim is below
        // exp(-121), smaller than the least positive f32 subnormal.
        if (h >= 2.2 * rad) { continue; }
        let soft = 0.28 * rad;
        let body = 1.0 - smoothstep(-soft, soft, h);
        let rim = exp(-(h * h) / (0.04 * rad * rad));
        let disp = mix(vec3<f32>(0.55, 0.75, 1.0), vec3<f32>(1.0, 0.6, 0.35), smoothstep(-0.12 * rad, 0.12 * rad, h));
        out = out + tint * (0.18 * g.z * select(1.0, CAM_FLARE_GHOST_GAIN, SF_CAM_FLARE) * (0.45 * body + 0.55 * rim * disp));
    }
    return out * s;
}

/// Filmic optical bloom silk & Kodak-style warm red-amber emulsion halation along
/// high-contrast bright-to-dark optical boundaries (sunlit Victorian glass mullions,
/// water specular glints, backlit palms, and sunlit Windmill window frames). Driven
/// strictly by excess scattered bloom (`max(b - part, 0)`) with a resolution-independent
/// angular halation gather (`2.8 / 1080` of frame height), so uniform clear skies
/// and flat sunlit walls remain completely crisp and un-tinted at both 1080p and 4K.
fn cam_filmic_halation(
    c: vec3<f32>,
    b: vec3<f32>,
    part: vec3<f32>,
    uv: vec2<f32>,
    dims: vec2<f32>,
    e_bloom: f32,
) -> vec3<f32> {
    if (!(e_bloom > 1e-6)) {
        return vec3<f32>(0.0);
    }
// sf:PHOTOREAL|OPTICS_PBR_ALL+
    // (`--photoreal` / `--optics-pbr`) zero milky wide-bloom silk; restrict warm red-amber film
    // halation strictly to genuinely intense over-white bright sources adjacent to dark areas
    // (night storefronts, red traffic signals, headlights, sharp sun glints) — never sunlit stone
    // columns or overcast skies.
    let r_uv = vec2<f32>(dims.y / max(dims.x, 1.0), 1.0) * (2.0 / 1080.0);
    let b_wide = 0.25 * (
        max(textureSampleLevel(bloom_tex, ph_lin, uv + vec2<f32>(r_uv.x, r_uv.y), 0.0).rgb, vec3<f32>(0.0)) +
        max(textureSampleLevel(bloom_tex, ph_lin, uv + vec2<f32>(-r_uv.x, r_uv.y), 0.0).rgb, vec3<f32>(0.0)) +
        max(textureSampleLevel(bloom_tex, ph_lin, uv + vec2<f32>(r_uv.x, -r_uv.y), 0.0).rgb, vec3<f32>(0.0)) +
        max(textureSampleLevel(bloom_tex, ph_lin, uv + vec2<f32>(-r_uv.x, -r_uv.y), 0.0).rgb, vec3<f32>(0.0))
    );
    let ex_hal = max(mix(b, b_wide, 0.50) - part, vec3<f32>(0.0));
    let ex_hal_y = dot(ex_hal, CAM_LW) * e_bloom;
    if (!(ex_hal_y > 0.10)) {
        return vec3<f32>(0.0);
    }
    let cur_y = dot(c, CAM_LW) * e_bloom;
    let dark_edge = 1.0 - smoothstep(0.18, 0.92, cur_y);
    let hal_gate = smoothstep(0.12, 0.46, ex_hal_y);
    let hal_e = min(ex_hal_y * (0.11 * hal_gate * dark_edge), 0.095);
    return vec3<f32>(1.0, 0.28, 0.06) * (hal_e / e_bloom);
// sf:PHOTOREAL|OPTICS_PBR_ALL-
    let excess = max(b - part, vec3<f32>(0.0));
    let ex_y = dot(excess, CAM_LW) * e_bloom;
    let r_uv = vec2<f32>(dims.y / max(dims.x, 1.0), 1.0) * (2.8 / 1080.0);
    let b_wide = 0.25 * (
        max(textureSampleLevel(bloom_tex, ph_lin, uv + vec2<f32>(r_uv.x, r_uv.y), 0.0).rgb, vec3<f32>(0.0)) +
        max(textureSampleLevel(bloom_tex, ph_lin, uv + vec2<f32>(-r_uv.x, r_uv.y), 0.0).rgb, vec3<f32>(0.0)) +
        max(textureSampleLevel(bloom_tex, ph_lin, uv + vec2<f32>(r_uv.x, -r_uv.y), 0.0).rgb, vec3<f32>(0.0)) +
        max(textureSampleLevel(bloom_tex, ph_lin, uv + vec2<f32>(-r_uv.x, -r_uv.y), 0.0).rgb, vec3<f32>(0.0))
    );
    let ex_hal = max(mix(b, b_wide, 0.65) - part, vec3<f32>(0.0));
    let ex_hal_y = dot(ex_hal, CAM_LW) * e_bloom;
    if (!(ex_y > 1e-4) && !(ex_hal_y > 1e-4)) {
        return vec3<f32>(0.0);
    }
    let gate = smoothstep(0.008, 0.085, ex_y);
    let silk = excess * (0.42 * gate);
    let cur_y = dot(c, CAM_LW) * e_bloom;
    let dark_edge = 1.0 - smoothstep(0.24, 1.35, cur_y);
    let hal_gate = smoothstep(0.008, 0.085, ex_hal_y);
    let hal_e = min(ex_hal_y * (0.36 * hal_gate * dark_edge), 0.32);
    let hal = vec3<f32>(1.0, 0.30, 0.08) * (hal_e / e_bloom);
    return silk + hal;
// sf:end
}

// sf:CLEAR_WATER-
/// Resolution-independent 35mm film grain: identical native `ph_grain` up to 1440p,
/// and smooth variance-normalized two-octave film grain above 1440p (4K `3840x2160`)
/// so grain stays fine and organic rather than shrinking into 1-px aliasing specks.
fn cam_grain_4k(pos: vec2<f32>, dims: vec2<f32>, seed: u32) -> f32 {
    if (dims.y <= 1440.0) {
        return ph_grain(vec2<i32>(pos), seed, 5u);
    }
    let p0 = pos * (1440.0 / dims.y);
    let i0 = vec2<i32>(floor(p0));
    let f0 = fract(p0);
    let w0 = f0 * f0 * (3.0 - 2.0 * f0);
    let a0 = mix(ph_rand(i0, seed, 5u), ph_rand(i0 + vec2<i32>(1, 0), seed, 5u), w0.x);
    let b0 = mix(ph_rand(i0 + vec2<i32>(0, 1), seed, 5u), ph_rand(i0 + vec2<i32>(1, 1), seed, 5u), w0.x);
    let g0 = mix(a0, b0, w0.y);
    let s0 = ((1.0 - w0.x) * (1.0 - w0.x) + w0.x * w0.x) * ((1.0 - w0.y) * (1.0 - w0.y) + w0.y * w0.y);

    let p1 = p0 + vec2<f32>(0.5);
    let i1 = vec2<i32>(floor(p1));
    let f1 = fract(p1);
    let w1 = f1 * f1 * (3.0 - 2.0 * f1);
    let a1 = mix(ph_rand(i1, seed, 6u), ph_rand(i1 + vec2<i32>(1, 0), seed, 6u), w1.x);
    let b1 = mix(ph_rand(i1 + vec2<i32>(0, 1), seed, 6u), ph_rand(i1 + vec2<i32>(1, 1), seed, 6u), w1.x);
    let g1 = mix(a1, b1, w1.y);
    let s1 = ((1.0 - w1.x) * (1.0 - w1.x) + w1.x * w1.x) * ((1.0 - w1.y) * (1.0 - w1.y) + w1.y * w1.y);

    return (g0 + g1) * inverseSqrt(max((s0 + s1) * (1.0 / 3.0), 1e-4));
}

/// (`--game-cinematic`) Resolution-independent 2-octave smooth photochemical emulsion grain
/// at ALL display resolutions (including 1080p, ~1.3 px cluster size @ 1080p equivalent) with
/// subtle C/M/Y dye-cloud RGB correlation (86% luma + 14% subtle chroma, zero digital static).
fn cam_grain_octave(p: vec2<f32>, seed: u32, salt: u32) -> f32 {
    let i0 = vec2<i32>(floor(p));
    let f0 = fract(p);
    let w0 = f0 * f0 * (3.0 - 2.0 * f0);
    let a0 = mix(ph_rand(i0, seed, salt), ph_rand(i0 + vec2<i32>(1, 0), seed, salt), w0.x);
    let b0 = mix(ph_rand(i0 + vec2<i32>(0, 1), seed, salt), ph_rand(i0 + vec2<i32>(1, 1), seed, salt), w0.x);
    let g0 = mix(a0, b0, w0.y);
    let s0 = ((1.0 - w0.x) * (1.0 - w0.x) + w0.x * w0.x) * ((1.0 - w0.y) * (1.0 - w0.y) + w0.y * w0.y);
    let p1 = p + vec2<f32>(0.5);
    let i1 = vec2<i32>(floor(p1));
    let f1 = fract(p1);
    let w1 = f1 * f1 * (3.0 - 2.0 * f1);
    let a1 = mix(ph_rand(i1, seed, salt + 1u), ph_rand(i1 + vec2<i32>(1, 0), seed, salt + 1u), w1.x);
    let b1 = mix(ph_rand(i1 + vec2<i32>(0, 1), seed, salt + 1u), ph_rand(i1 + vec2<i32>(1, 1), seed, salt + 1u), w1.x);
    let g1 = mix(a1, b1, w1.y);
    let s1 = ((1.0 - w1.x) * (1.0 - w1.x) + w1.x * w1.x) * ((1.0 - w1.y) * (1.0 - w1.y) + w1.y * w1.y);
    return (g0 + g1) * inverseSqrt(max((s0 + s1) * (1.0 / 3.0), 1e-4));
}

fn cam_grain_filmic(pos: vec2<f32>, dims: vec2<f32>, seed: u32) -> vec3<f32> {
    let p = pos * (1080.0 / max(dims.y, 1.0)) * 0.78;
    let gl = cam_grain_octave(p, seed, 5u);
    let gr = cam_grain_octave(p + vec2<f32>(17.3, 9.1), seed, 7u);
    let gg = cam_grain_octave(p + vec2<f32>(31.7, 23.4), seed, 9u);
    let gb = cam_grain_octave(p + vec2<f32>(47.1, 13.9), seed, 11u);
    return vec3<f32>(gl) * 0.86 + vec3<f32>(gr, gg, gb) * 0.14;
}

// sf:PHOTOREAL&!CLEAR_WATER+
/// Smooth variance-normalized bilinear value-noise octave in ~N(0, 1).
fn cam_grain_oct(p: vec2<f32>, seed: u32, k: u32) -> f32 {
    let i0 = vec2<i32>(floor(p));
    let f0 = fract(p);
    let w = f0 * f0 * (3.0 - 2.0 * f0);
    let a = mix(ph_rand(i0, seed, k), ph_rand(i0 + vec2<i32>(1, 0), seed, k), w.x);
    let b = mix(ph_rand(i0 + vec2<i32>(0, 1), seed, k), ph_rand(i0 + vec2<i32>(1, 1), seed, k), w.x);
    let s = ((1.0 - w.x) * (1.0 - w.x) + w.x * w.x) * ((1.0 - w.y) * (1.0 - w.y) + w.y * w.y);
    return mix(a, b, w.y) * inverseSqrt(max(s * (1.0 / 3.0), 1e-4));
}

/// (`--photoreal`, post-TAA) Resolution-independent 35mm organic dye-cloud film grain:
/// two-octave correlated luminance grain (~1.2 px cluster scale at 1080p, matching angular
/// scale at 1440p and 4K) plus subtle zero-mean RGB emulsion dye variation.
fn cam_grain_photoreal(pos: vec2<f32>, dims: vec2<f32>, seed: u32) -> vec3<f32> {
    let p0 = pos * (900.0 / max(dims.y, 1.0));
    let s = seed * 7u;
    let g0 = cam_grain_oct(p0, s, 0u);
    let g1 = cam_grain_oct(p0 * 1.65 + vec2<f32>(17.3, 9.1), s + 1u, 1u);
    let gl = g0 * 0.72 + g1 * 0.694;
    let cr = cam_grain_oct(p0 * 0.85 + vec2<f32>(3.7, 11.2), s + 2u, 0u);
    let cg = cam_grain_oct(p0 * 0.85 + vec2<f32>(21.4, 5.8), s + 3u, 1u);
    let cb = cam_grain_oct(p0 * 0.85 + vec2<f32>(13.9, 29.3), s + 4u, 2u);
    let cm = (cr + cg + cb) * (1.0 / 3.0);
    let chroma = vec3<f32>(cr - cm, cg - cm, cb - cm);
    return vec3<f32>(gl) * 0.88 + chroma * 0.16;
}
// sf:end

/// Authentic 35mm photographic film tone mapping & print-stock finish in exposed linear space
/// (`SF_CINEMATIC_SHADERS`, anchored at 0.18 middle grey):
/// - Film S-curve toe density (-5.5..-0.35 EV) with warm-preserving shadow tone (keeps warm
///   Carnelian granite/wood/brick shadows rich umber while keeping neutral/cool shadows crisp slate);
/// - Clean photographic midtone contrast & subtle Oklab dye vitality (-1.5..+1.5 EV);
/// - Silky AgX-inspired highlight shoulder compression above +1.65 EV (stronger inside artificially
///   lit transit stations via `cine.cam9.w`) so bright fluorescent ceiling louvers, backlit signs,
///   and floor specular glints roll off smoothly to creamy white instead of harsh digital clipping.
/// (`--game-cinematic`) keeps its own print-stock finish (the lookdev pass's tuning).
/// (`--photoreal`) its own neutral-white finish (the `PHOTOREAL+` region) replaces both.
fn cam_filmic_finish(x0: vec3<f32>) -> vec3<f32> {
    let x = max(x0, vec3<f32>(0.0));
    let y = dot(x, CAM_LW);
    if (!(y > 1e-9)) {
        return x;
    }
    let ev = log2(y / 0.18);
// sf:PHOTOREAL+
    // (`--photoreal`) subtle mid-to-deep shadow tonal sculpting (-4.2 .. -0.6 EV), zero lift or crush on black.
    let shadow_band = smoothstep(-4.8, -2.6, ev) * (1.0 - smoothstep(-1.4, -0.2, ev));
    let y_sculpt = 1.0 - 0.050 * shadow_band;
    // Keep real SF sunlit whites crisp neutral white (avoid artificial yellow-cream wash).
    let blue_excess = (x.b - 0.5 * (x.r + x.g)) / max(y, 1e-4);
    let not_sky = 1.0 - smoothstep(0.02, 0.16, blue_excess);
    let hi_w = smoothstep(1.2, 3.4, ev) * not_sky;
    let warm_tint = mix(vec3<f32>(1.0), vec3<f32>(1.008, 1.002, 0.992), hi_w);
    return x * (warm_tint * y_sculpt);
// sf:PHOTOREAL-
    if (SF_GAME_CINEMATIC) {
        // (`--game-cinematic`) mid-to-deep shadow sculpting and a warm golden highlight shoulder
        // kept strictly off cobalt blue skies, as the lookdev pass was tuned.
        let shadow_band_gc = smoothstep(-4.8, -2.6, ev) * (1.0 - smoothstep(-1.4, -0.2, ev));
        let y_sculpt = 1.0 - 0.115 * shadow_band_gc;
        let blue_excess_gc = (x.b - 0.5 * (x.r + x.g)) / max(y, 1e-4);
        let not_sky_gc = 1.0 - smoothstep(0.02, 0.16, blue_excess_gc);
        let hi_w_gc = smoothstep(1.1, 3.2, ev) * not_sky_gc;
        let warm_tint_gc = mix(vec3<f32>(1.0), vec3<f32>(1.045, 1.008, 0.935), hi_w_gc);
        return x * (warm_tint_gc * y_sculpt);
    }
    let st_w = clamp(cine.cam9.w, 0.0, 1.0);
    // 1) Photographic film S-curve luminance shaping (exact identity at middle grey `ev = 0`):
    //    - Deep shadow toe density (-5.5 .. -0.35 EV) without crushing black texture
    //    - Subtle midtone contrast punch (-1.5 .. +1.5 EV)
    //    - Smooth rational highlight shoulder above +1.65 EV preventing hard 250+ lamp plateaus
    let toe_w = smoothstep(-5.8, -2.9, ev) * (1.0 - smoothstep(-1.35, -0.25, ev));
    let mid_w = 1.0 - smoothstep(0.95, 2.55, abs(ev));
    let sh_knee = mix(1.85, 1.55, st_w);
    let sh_k = mix(0.12, 0.28, st_w);
    let d_hi = max(ev - sh_knee, 0.0);
    let ev_hi = d_hi / (1.0 + sh_k * d_hi) - d_hi;
    let ev_out = ev - (0.16 + 0.16 * st_w) * toe_w + (0.055 + 0.045 * st_w) * ev * mid_w + ev_hi;
    let y_scale = exp2(ev_out - ev);
    // 2) Warm-preserving shadow tone: preserve natural deep umber on warm stone/granite/wood
    //    shadows (`x.r > x.b`), while giving neutral/cool shadows a subtle crisp 35mm slate depth.
    let shadow_band = smoothstep(-5.2, -2.4, ev) * (1.0 - smoothstep(-1.4, -0.25, ev));
    let warm_surf = smoothstep(0.03, 0.24, (x.r - x.b) / max(y, 1e-4));
    let cool_sh = vec3<f32>(0.965, 0.994, 1.042);
    let warm_sh = vec3<f32>(1.018, 0.996, 0.972);
    let shadow_tone = mix(vec3<f32>(1.0), mix(cool_sh, warm_sh, warm_surf), shadow_band * mix(0.62, 0.72, st_w));
    // 3) Creamy photographic highlight shoulder tint (> +1.1 EV), kept strictly off blue skies
    //    and cool-white daylight marble/aluminum louvers so warm/cool separation stays authentic.
    let blue_excess = (x.b - 0.5 * (x.r + x.g)) / max(y, 1e-4);
    let not_sky = 1.0 - smoothstep(0.015, 0.14, blue_excess);
    let hi_w = smoothstep(1.10, 3.2, ev) * not_sky * (1.0 - 0.55 * st_w);
    let warm_tint = mix(vec3<f32>(1.0), vec3<f32>(1.028, 1.005, 0.962), hi_w);
    var res = x * (shadow_tone * warm_tint * y_scale);
    // 4) Subtle film-dye midtone chroma vitality (-1.6 .. +1.6 EV, zero boost on clipped lights).
    let yr = dot(res, CAM_LW);
    let chroma_w = smoothstep(-2.4, -0.8, ev) * (1.0 - smoothstep(1.1, 2.5, ev));
    let sat_boost = 1.0 + (0.045 + 0.045 * st_w) * chroma_w;
    res = max(vec3<f32>(yr) + (res - vec3<f32>(yr)) * sat_boost, vec3<f32>(0.0));
    return res;
// sf:end
}

// sf:SHADE_TONE+
/// (`--shade-tone`) the day camera's shadow response, as a gain on the finished display. From
/// where the camera's curve first falls faster than one display stop a scene stop (0.21 stop
/// over middle grey) down to the clear-sky shade's level it falls one display stop a scene stop
/// (the off curve: 1.0 to 2.1 there); deeper it keeps the off curve's own shape, one gain on
/// the display, so tyres, trim, paint and a black surface's texture keep their stops. Sunlit
/// surfaces from 0.21 stop over grey up, night, a covered sky, a lift, garage or station, the
/// bore and a frame the meter already exposes for its shade are unchanged.
///
/// The switch's share of the frame: the photographic day (`cine.grade.w`), the sunlit meter's
/// outdoor day share (`cine.cam8.z`), the bore's awareness (`cine.cam9.x`: none from half of
/// it, 10 m in), the sky's cover (`look.wx.x`), and the meter's lift over the hour's exposure:
/// all of it up to the lift that puts sunlit asphalt at the day key (1.6 EV: the asphalt at
/// -1.1 EV at the hour's exposure, cine_post.rs `CAM_SUNLIT_EV`, to `CAM_PHOTO_METER_EV` +0.5),
/// none at the day meter's largest lift (`CAM_PHOTO_METER_LIFT_EV` 2.5), where the frame is
/// exposed for its shade (the B38 mission-sidewalk and market-court poses: 2.5).
fn cam_shade_weight() -> f32 {
    let meter_ev = log2(max(cam_state.gain, 1e-6));
    return clamp(cine.grade.w, 0.0, 1.0) * clamp(cine.cam8.z, 0.0, 1.0)
        * (1.0 - smoothstep(0.0, 0.5, clamp(cine.cam9.x, 0.0, 1.0)))
        * (1.0 - smoothstep(0.25, 0.75, clamp(look.wx.x, 0.0, 1.0)))
        * (1.0 - smoothstep(1.6, 2.5, meter_ev));
}

/// (`--shade-tone`) where the day curve (`cam_photo_agx`, the hour's table and the gamut's edge)
/// first falls faster than one display stop a scene stop: 0.21074 stop over middle grey.
const CAM_SHADE_T0: f32 = -0.21074;

/// (`--shade-tone`) the display stops added to a tone input `t` stops under middle grey: the
/// off curve's fall in excess of one display stop a scene stop, summed from `CAM_SHADE_T0` and
/// faded out from 1.7 to 3.3 stops under (a polynomial within 0.003 stop of it; 1.66 stops from
/// 3.3 under on). One display stop a scene stop: a reproduction that keeps the scene's ratios
/// (colorimetric; the B39 shade critique's "about 1 display stop per scene stop" in shade; no
/// photograph here measures it alone). 2.5 stops under, the fade's middle: the clear-sky shade on
/// asphalt, 2.74 stops (Market Street, 2014: 0.152) under sunlit asphalt drawn up to half a stop
/// under grey (sRGB 114-154 in the photographs, 123-132 on the sunlit meter's frames,
/// cine_post.rs `CAM_SUNLIT_EV`). 1.6 stops: the narrowest fade that bends no harder than the
/// off curve itself (0.09 of slope per sixteenth of a stop).
fn cam_shade_rise(t: f32) -> f32 {
    let v = clamp(t - CAM_SHADE_T0, 0.0, 3.3 - CAM_SHADE_T0);
    if (v <= 0.0) {
        return 0.0;
    }
    let u = v * (2.0 / (3.3 - CAM_SHADE_T0)) - 1.0;
    return max(0.0, 0.6958035 + u * (1.460193 + u * (0.8713188 + u * (-0.8680393
        + u * (-1.771513 + u * (0.2636491 + u * (1.469456 + u * (-0.02490302 - 0.4341652 * u))))))));
}

/// (`--shade-tone`) the gain on a tone input `x`'s display, a channel at a time: the rise at its
/// luminance, and under grey each channel's own (its chroma then falls as its channel curves
/// do, one stop a stop down to the shade and the off curve's under it). One where the rise is
/// none (0.21 stop over grey and up), and where the weight is under a thousandth (at most 0.002
/// stop): a frame at the meter's largest lift, or the day's last light, is the same bits as off.
fn cam_shade_gain(x: vec3<f32>) -> vec3<f32> {
    let w = cam_shade_weight();
    let c = max(x, vec3<f32>(0.0));
    let y = dot(c, CAM_LW);
    if (!(w > 1e-3) || !(y > 1e-12) || y >= 0.18 * exp2(-CAM_SHADE_T0)) {
        return vec3<f32>(1.0);
    }
    let t = log2(0.18 / y);
    let rise = cam_shade_rise(t);
    let tc = log2(vec3<f32>(0.18) / max(c, vec3<f32>(1e-12)));
    let own = vec3<f32>(cam_shade_rise(tc.x), cam_shade_rise(tc.y), cam_shade_rise(tc.z));
    let k = smoothstep(CAM_SHADE_T0, CAM_SHADE_T0 + 1.0, t);
    return exp2(w * (vec3<f32>(rise) + k * (own - vec3<f32>(rise))));
}

/// (`--shade-tone`) the gain read before the curve, carried to the finished display: one under
/// `--one-camera`, whose branch has no shade tone.
var<private> cam_shade_read: vec3<f32> = vec3<f32>(1.0);

// sf:end
/// The camera model's display value of a pixel.
fn cine_camera(pos: vec2<f32>, dims: vec2<f32>) -> vec4<f32> {
// sf:HYPER_TONEMAP+
    if (!SF_ONE_CAMERA && cine.cam2.z < 1.5) {
        return cine_camera_hyper(pos, dims);
    }
// sf:end
    let centre = textureLoad(hdr, vec2<i32>(pos), 0);
    var c = cam_lens(pos, dims, centre.rgb);
    // keep gameplay crisp: bypass legacy single-pass cam_dof when dedicated 3-pass DoF (`--dof`)
    // runs or `--no-dof` zeroes `cam4.w`; otherwise only apply past a 1.25 px circle of confusion.
    let pillar5_dof = SF_DOF && (u32(look.fog_color.w + 0.5) & 16u) != 0u;
    var coc0 = 0.0;
    if (!pillar5_dof) {
        coc0 = cam_coc(centre.a, dims);
        if (coc0 > 1.25 && cine.cam2.z < 1.5) {
            c = cam_dof(pos, dims, c, centre.a, coc0);
        }
    }
    if (any(c != c)) {
        c = vec3<f32>(0.0);
    }
    c = clamp(c, vec3<f32>(0.0), vec3<f32>(65504.0));
    let e0 = look.key.w;
    // (`EO_CAM_DEBUG=2`) the scene's log2 luminance exposed by the hour's exposure (before the
    // lens spreads anything and before the meter), over -16 .. +10 in two 8-bit channels (red
    // the coarse, green the fine part): the frame's own luminance, read back for tuning.
    if (cine.cam2.z > 1.5) {
        let t = clamp((log2(max(dot(c, CAM_LW) * e0, 1e-12)) + 16.0) / 26.0, 0.0, 1.0) * 255.0;
        var q = vec3<f32>(floor(t) / 255.0, fract(t), 0.0);
        if (look.post2.z > 0.0) {
            q = from_srgb(q);
        }
        return vec4<f32>(q, 1.0);
    }
    // the sharpen, before the lens spreads anything (the bloom is smooth already); not where
    // the focus blurs (it reads the unblurred neighbours).
    // (`--camera-sharpen`: stronger, `cam5.w`, with its unsharp band; `--photo-tonemap` softens
    // daytime base RCAS when `--camera-sharpen` is off while `photo_tonemap_terms` moderates `cam5.w` when on)
    var sharp_s = select(CAM_SHARPEN, cine.cam5.w, SF_CAM_SHARPEN);
    if (SF_PHOTO_TONEMAP && !SF_CAM_SHARPEN) {
        sharp_s = sharp_s * mix(1.0, 0.90, clamp(cine.grade.w, 0.0, 1.0));
    }
    c = mix(cam_sharpen(vec2<i32>(pos), c, e0 * cam_state.gain, sharp_s), c, smoothstep(0.6, 1.5, coc0));
    // the bloom, energy kept: the pixel gives up the share the lens spreads
    // (`cam_bloom_part`, as the prefilter took it at adapted exposure) and the levels give it back.
    // Skipped when photo mode already composited bloom upstream (`SF_PHOTO_MODE && cine.bloom.y > 0.5`).
    if (skyu.bloom.w > 0.5 && !(SF_PHOTO_MODE && cine.bloom.y > 0.5)) {
        let uv = pos / dims;
        let b = max(textureSampleLevel(bloom_tex, ph_lin, uv, 0.0).rgb, vec3<f32>(0.0));
        let g_bloom = select(1.0, clamp(cam_state.gain, 0.0625, 16.0), cam_state.init > 0.5 && cam_state.gain > 0.0 && cam_state.gain == cam_state.gain);
        let e_bloom = e0 * g_bloom;
        let part = cam_bloom_part(c, e_bloom);
        let base_c = max(c - part, vec3<f32>(0.0)) + b;
        c = base_c;
        if (SF_CINEMATIC_SHADERS) {
            c = c + cam_filmic_halation(c, b, part, uv, dims, e_bloom);
        }
        if (SF_CAM_ANAMORPHIC) {
            let hal_scale = select(1.0, select(0.62, 0.85, SF_PHOTOREAL || SF_OPTICS_PBR), SF_CINEMATIC_SHADERS);
            c = c + cam_anam_halation(base_c, b, part, uv, dims, e_bloom) * hal_scale;
        }
    }
    // (`--white-balance`) the camera's balance on the scene's light (cine_camera.wgsl `cam_adapt`).
    // (and the hour's preset, `cam7`: a warm golden hour, a cool blue hour, in the scene before the curve)
    var wbg = vec3<f32>(1.0);
    if (SF_CAM_WB) {
        if (cam_state.wb_ok > 0.5) {
            wbg = clamp(vec3<f32>(cam_state.wb_r, cam_state.wb_g, cam_state.wb_b), vec3<f32>(0.25), vec3<f32>(4.0));
        }
        if (cine.cam7.w > 0.0) {
            wbg = wbg * clamp(cine.cam7.xyz, vec3<f32>(0.5), vec3<f32>(2.0));
        }
        // (`--low-sun-balance`, natural_sky.rs) on surfaces (the sky's alpha is 65504) a
        // camera's preset in place of the hour's warm one
        if (skyu.extra2.w > 0.0 && centre.a < 60000.0) {
            let hour = select(vec3<f32>(1.0), clamp(cine.cam7.xyz, vec3<f32>(0.5), vec3<f32>(2.0)), cine.cam7.w > 0.0);
            wbg = wbg * mix(vec3<f32>(1.0), skyu.extra2.xyz / hour, skyu.extra2.w);
        }
        c = c * wbg;
        // the hour's saturation as the camera's colour rendering (about the colour's luminance;
        // the display transform's gamut edge takes what passes it)
        if (cine.cam7.w > 0.0) {
            let yl = dot(c, CAM_LW);
            c = vec3<f32>(yl) + (c - vec3<f32>(yl)) * clamp(cine.cam7.w, 0.5, 1.5);
        }
    }
    // the optical fall-off: a share of cos^4 of the field angle (subtly deeper prime-lens framing under
    // SF_CINEMATIC_SHADERS; moderated by day under `--photo-tonemap` so upper-edge sunlit curbs and sky
    // corners keep natural luminance; elliptical cylindrical entrance pupil under `--anamorphic-lens`).
    let tf = vec2<f32>(skyu.cluster.z * skyu.cluster.w, skyu.cluster.z);
    let ndc = pos / dims * 2.0 - 1.0;
    let a = ndc * tf;
    let a_opt = select(a, a * vec2<f32>(1.14, 0.90), SF_CAM_ANAMORPHIC);
    let c2 = 1.0 / (1.0 + dot(a_opt, a_opt));
    let anam_edge = select(1.0, 1.0 - 0.065 * smoothstep(0.68, 1.38, length(ndc * vec2<f32>(1.08, 0.92))), SF_CAM_ANAMORPHIC);
// sf:PHOTOREAL+
    // (`--photoreal`) realistic coated full-frame prime cos^4 fall-off (0.14 -> ~-10% corners),
    // applied consistently across scene and optical flare/diffraction.
    let vig = (1.0 - 0.14 * (1.0 - c2 * c2)) * anam_edge;
    c = c * vig;
// sf:PHOTOREAL-
    let vig_k = select(CAM_VIGNETTE, CAM_VIGNETTE * 1.18, SF_CINEMATIC_SHADERS);
    let vig_s = select(vig_k, vig_k * mix(1.0, 0.60, clamp(cine.grade.w, 0.0, 1.0)), SF_PHOTO_TONEMAP);
    let vig = max((1.0 - vig_s * (1.0 - c2 * c2)) * anam_edge, select(0.0, 0.66, SF_CAM_ANAMORPHIC));
    c = c * vig;
// sf:end
    var d: vec3<f32>;
    if (AGX_ACTIVE) {
        let gain = select(1., cam_state.gain, cam_state.init > .5 && cam_state.gain > 0.);
        let exposure = e0 * gain;
        var sensor = c * exposure;
        // Optional lens effects belong to the exposed image before the
        // display transform. The Hyper camera has its own return above.
// sf:ANAMORPHIC_FLARE+
        let spikes = select(.42, .32, SF_CAM_ANAMORPHIC);
        sensor += (cam_flare(pos, dims) + spikes * cam_spikes(pos, dims)) * (wbg * vig);
// sf:end
        if (SF_CAM_ANAMORPHIC) {
            sensor += cam_anamorphic(pos, pos / dims, dims, exposure) * (wbg * vig);
        }
        return finish_agx(sensor, pos);
    }
    var exposed: vec3<f32>;
    if (SF_ONE_CAMERA) {
        // (`--one-camera`, CA1; one_camera.rs) the metered exposure alone (no local exposure, push,
        // shade balance or finish), the lens's glare, the plain response, no grade table.
        var xo = c * (e0 * cam_state.gain);
        xo = xo + cam_flare(pos, dims) * select(wbg, wbg * vig, SF_CAM_ANAMORPHIC);
        if (SF_CAM_FLARE) {
            xo = xo + cam_spikes(pos, dims) * select(wbg, wbg * vig, SF_CAM_ANAMORPHIC);
        }
        if (SF_CAM_ANAMORPHIC) {
            let g_anam = select(1.0, clamp(cam_state.gain, 0.0625, 16.0), cam_state.init > 0.5 && cam_state.gain > 0.0 && cam_state.gain == cam_state.gain);
            let e_anam = e0 * g_anam;
            var anam_add = cam_anam_prime_bloom_veil(pos / dims, dims, c, e_anam)
                + cam_anam_prime_micro_glints(pos, dims, c, e_anam)
                + cam_anam_prime_sun(pos, dims);
            if (!SF_CAM_FLARE) {
                anam_add = anam_add + cam_anam_prime_point(pos, dims);
            }
            xo = xo + min(anam_add, vec3<f32>(ANAM_MAX_ADD)) * (wbg * vig);
        }
        if (SF_CAM_ADAPT_GLARE) {
            let g_glare = select(1.0, clamp(cam_state.gain, 0.0625, 16.0), cam_state.init > 0.5 && cam_state.gain > 0.0 && cam_state.gain == cam_state.gain);
            xo = xo + cam_adapt_glare(pos, pos / dims, dims, e0 * g_glare) * (wbg * vig);
        }
        if (SF_SENSOR_NOISE) {
            // (`--sensor-noise`) the sensor records the light the lens forms, with its noise.
            xo = cam_sensor_noise(xo, pos, u32(max(look.post2.w, 0.0)) % 4096u, e0 * cam_state.gain);
        }
        exposed = xo;
        d = to_srgb(cam_one_response(xo));
    } else {
        // the exposure (the hour's x the meter's), the local exposure, the sun's glare.
        var x = c * (e0 * cam_state.gain);
        x = x * cam_local(pos, dims, log2(max(dot(c * e0, CAM_LW), 1e-12)));
        x = cam_push(x);
        if (SF_CAM_SHADE_BAL && cam_state.shade_k > 0.0) {
            // (`--shade-balance`) the shade's cast taken off as far as the pixel lies in shade at the
            // hour's exposure (its luminance kept): only the light's colour moves, not the surface's chroma.
            let yb = dot(x, CAM_LW);
            let w = 1.0 - smoothstep(CAM_SHADE_BAL_PX_EV.x, CAM_SHADE_BAL_PX_EV.y, log2(max(dot(c * e0, CAM_LW), 1e-12) / 0.18) + min(skyu.bloom_w2.x + 1.0, 0.0));
            let k = cam_state.shade_k * w;
            let xb = x * exp2(vec3<f32>(k, 0.0, -k));
            x = xb * (yb / max(dot(xb, CAM_LW), 1e-12));
        }
        if (SF_CAM_TONE) {
            // (`--camera-tone`) the shade's colour toward neutral (`cam5.z` of its chroma kept from
            // `CAM_TONE_SHADE_EV.x` EV about grey down, all of it from `.y` up): an open shade's sky
            // blue and a deck's orange bounce read near grey against the warm light.
            let yx = dot(x, CAM_LW);
            let ks = mix(cine.cam5.z, 1.0, smoothstep(CAM_TONE_SHADE_EV.x, CAM_TONE_SHADE_EV.y, log2(max(yx, 1e-12) / 0.18)));
            x = max(vec3<f32>(yx) + (x - vec3<f32>(yx)) * ks, vec3<f32>(0.0));
            // the lens's veiling glare as a floor: `cam5.x` of the metered mean (exposed).
            // (`--game-cinematic` / `--optics-pbr`) Keep black floor strictly at 0.0 before the H&D shadow toe.
            if (!SF_GAME_CINEMATIC && !SF_OPTICS_PBR) {
                x = x + vec3<f32>(cine.cam5.x * exp2(clamp(cam_state.mean, -20.0, 8.0)) * cam_state.gain);
            }
        }
// sf:PHOTOREAL+
        // Apply cos^4 optical fall-off consistently to lens flare and softly restrained lamp spikes.
        x = x + cam_flare(pos, dims) * (wbg * vig);
        if (SF_CAM_FLARE) {
            let sp_k_pr = select(0.45, 0.85, SF_CAM_ANAMORPHIC);
            x = x + cam_spikes(pos, dims) * (wbg * (sp_k_pr * vig));
        }
// sf:PHOTOREAL-
        x = x + cam_flare(pos, dims) * select(wbg, wbg * vig, SF_CAM_ANAMORPHIC);
        // (`--lens-flare`) the point sources' diffraction spikes (look_cine_flare.wgsl).
        if (SF_CAM_FLARE) {
            x = x + cam_spikes(pos, dims) * select(wbg, wbg * vig, SF_CAM_ANAMORPHIC);
        }
// sf:end
        // (`--anamorphic-lens`, post-TAA scene-linear HDR pre-tonemap) vintage 2x cylindrical
        // prime bloom streaks, golden-hour & skylight veiling glare, micro-specular glints, and solar optics.
        if (SF_CAM_ANAMORPHIC) {
            let g_anam = select(1.0, clamp(cam_state.gain, 0.0625, 16.0), cam_state.init > 0.5 && cam_state.gain > 0.0 && cam_state.gain == cam_state.gain);
            let e_anam = e0 * g_anam;
            var anam_add = cam_anam_prime_bloom_veil(pos / dims, dims, c, e_anam)
                + cam_anam_prime_micro_glints(pos, dims, c, e_anam)
                + cam_anam_prime_sun(pos, dims);
            if (!SF_CAM_FLARE) {
                anam_add = anam_add + cam_anam_prime_point(pos, dims);
            }
            x = x + min(anam_add, vec3<f32>(ANAM_MAX_ADD)) * (wbg * vig);
        }
        // (`--adapt-glare`, post-TAA scene-linear HDR pre-tonemap) transient dark-to-light eye-adaptation glare.
        if (SF_CAM_ADAPT_GLARE) {
            let g_glare = select(1.0, clamp(cam_state.gain, 0.0625, 16.0), cam_state.init > 0.5 && cam_state.gain > 0.0 && cam_state.gain == cam_state.gain);
            x = x + cam_adapt_glare(pos, pos / dims, dims, e0 * g_glare) * (wbg * vig);
        }
        if (SF_CINEMATIC_SHADERS || SF_GAME_CINEMATIC) {
// sf:PALACE_LAGOON+
            let local_day = palace_day();
            x = mix(cam_filmic_finish(x), palace_daylight(x), 0.80 * local_day);
// sf:PALACE_LAGOON-
            x = cam_filmic_finish(x);
// sf:end
        }
// sf:PALACE_GARDEN+
        // Diffuse daylight under a marine layer. Meter the reflected middle
        // values independently of the bright sky and unlit shadow floor.
        let cloud_fill = smoothstep(0.30, 0.86, look.wx.x) * clamp(cine.grade.w, 0.0, 1.0);
        let reflected = dot(max(x, vec3<f32>(0.)), CAM_LW);
        let print_weight = smoothstep(0.004, 0.046, reflected) * (1.0 - smoothstep(0.26, 0.88, reflected));
        x *= vec3<f32>(1.0) + vec3<f32>(0.32, 0.26, 0.24) * cloud_fill * print_weight;
// sf:end
        if (CINEMATIC_SURFACES) {
            // Preserve chromaticity through the lower stops. The shoulder
            // compresses only above diffuse white and retains highlight order.
            let rgb = max(x, vec3<f32>(0.0));
            let y = dot(rgb, CAM_LW);
            let foot = smoothstep(0.002, 0.036, y) * (1.0 - smoothstep(0.045, 0.18, y));
            let excess = max(0.0, y - 1.0);
            let roll = 1.0 / (1.0 + 0.16 * excess);
            let gain = 1.0 - (1.0 - roll) * excess / max(y, 0.001);
            x = rgb * ((1.0 - 0.095 * foot) * gain);
        }
// sf:SHADE_TONE+
        let shade_gain = cam_shade_gain(x);
        cam_shade_read = shade_gain;
// sf:end
        exposed = x;
        // (`--camera-hue`) the curve on the luminance, the colour the scene's; else per channel.
        // (`--photo-tonemap`) daytime photographic AgX inset + velvety toe + airy shoulder, fading
        // smoothly to the baseline path across sunrise/sunset so blue hour and night stay untouched.
        if (SF_CAM_HUE) {
            if (SF_PHOTO_TONEMAP) {
                let pw = clamp(cine.grade.w, 0.0, 1.0);
                if (pw >= 0.999) {
                    d = to_srgb(cam_photo_agx(x));
                } else if (pw > 0.001) {
                    d = to_srgb(mix(cam_hue_tone(x), cam_photo_agx(x), pw));
                } else {
                    d = to_srgb(cam_hue_tone(x));
                }
            } else {
                d = to_srgb(cam_hue_tone(x));
            }
        } else {
            if (SF_PHOTO_TONEMAP) {
                let pw = clamp(cine.grade.w, 0.0, 1.0);
                if (pw >= 0.999) {
                    d = to_srgb(cam_photo_agx(x));
                } else if (pw > 0.001) {
                    d = to_srgb(mix(cam_agx(x), cam_photo_agx(x), pw));
                } else {
                    d = to_srgb(cam_agx(x));
                }
            } else {
                d = to_srgb(cam_agx(x));
            }
        }
        // the hour's grade (cine_post.rs bakes the camera's keys when the model is on).
        d = textureSampleLevel(cine_lut, cine_samp, d * cine.grade.y + vec3<f32>(cine.grade.z), 0.0).rgb;
        // (`--camera-tone`) the table is open at the top: its colour brought into the display's
        // gamut by the soft edge (`cam_gamut`), not clipped a channel at a time.
        if (SF_CAM_TONE) {
            d = to_srgb(cam_gamut(from_srgb(max(d, vec3<f32>(0.0)))));
        }
        // (`--camera-colour`) the camera's colour rendering, after the grade (camera_colour.rs).
        if (SF_CAM_COLOUR) {
            d = to_srgb(cam_colour(from_srgb(clamp(d, vec3<f32>(0.0), vec3<f32>(1.0)))));
        }
        // (`--camera-curve`) one display tone curve on the lightness, after the colour (camera_curve.rs).
        if (SF_CAM_CURVE) {
            d = to_srgb(cam_curve(from_srgb(clamp(d, vec3<f32>(0.0), vec3<f32>(1.0)))));
        }
    }
// sf:CLEAR_WATER-
    // film grain: one luminance pattern a little over a pixel across (`ph_grain` / `cam_grain_4k`,
    // about Gaussian), peaking in the shadows and low mid-tones (`cam2.x` at its peak: more at night),
    // clean in bright skies/highlights, fading cleanly to zero at true black. Under `SF_CINEMATIC_SHADERS`,
    // adds tactile organic 35mm emulsion texture with whisper-subtle silver-halide dye variation.
    // (`--sensor-noise` with `--one-camera`) the sensor's noise is in the exposure above: no grain here.
    if (!(SF_SENSOR_NOISE && SF_ONE_CAMERA)) {
    let y = clamp(dot(d, CAM_LW), 0.0, 1.0);
    let seed = u32(max(look.post2.w, 0.0)) % 4096u;
// sf:PHOTOREAL&!CLEAR_WATER+
    // (`--photoreal`, post-TAA) exposure-density-enveloped 35mm organic dye-cloud film grain:
    // strictly 0 in deep shadows (`y < 0.06`, keeping night dark dirt & crevices silky clean and
    // preserving `f(0) = 0`) and gone in bright skies (`y > 0.66`), right before triangular dither.
    let gw_p = smoothstep(0.06, 0.18, y) * (1.0 - smoothstep(0.36, 0.66, y));
    let amp_p = cine.cam2.x * select(1.0, sqrt(clamp(cam_state.gain, 0.6, 1.5)), SF_CAM_TONE) * gw_p;
    d = clamp(d + cam_grain_photoreal(pos, dims, seed) * amp_p, vec3<f32>(0.0), vec3<f32>(1.0));
// sf:PHOTOREAL|CLEAR_WATER-
    if (SF_GAME_CINEMATIC) {
        let gw_gc = smoothstep(0.02, 0.14, y) * (1.0 - smoothstep(0.38, 0.72, y));
        let gain_k = select(1.0, sqrt(clamp(cam_state.gain, 0.5, 3.0)), SF_CAM_TONE);
        let amp_gc = cine.cam2.x * gain_k * gw_gc * 1.25;
        d = clamp(d + cam_grain_filmic(pos, dims, seed) * amp_gc, vec3<f32>(0.0), vec3<f32>(1.0));
    } else {
        let gw = select(
            smoothstep(0.02, 0.12, y) * (1.0 - smoothstep(0.35, 0.65, y)),
            smoothstep(0.015, 0.10, y) * (1.0 - smoothstep(0.38, 0.74, y)),
            SF_CINEMATIC_SHADERS
        );
        let g_gain = select(1.0, 2.35, SF_CINEMATIC_SHADERS);
        if (SF_CAM_TONE) {
            // (`--camera-tone`) the sensor's noise follows its gain (the meter's lift over the
            // hour's exposure, whose own grain is the night's or the day's: `cam2.x`).
// sf:SHADOW_GRAIN&!PHOTOREAL&!CLEAR_WATER+
            // Film grain lands in graded sRGB after temporal resolve. Keep
            // its RMS within the calibrated stock and one 8-bit code. A
            // raised meter must not amplify it again in the shadows. Reach
            // full density at the same code level as the fine film stock.
            let iso = sqrt(clamp(cam_state.gain, 0.5, 3.0));
            let stock = min(cine.cam2.x * min(iso, 1.0), 1.0 / 255.0);
            let density = smoothstep(0.015, 0.18, y) * (1.0 - smoothstep(0.38, 0.74, y));
            // The sensor's gain, where it gives more than the stock. By day the shutter
            // has the room, the camera stays at ISO 100 and the stock is all there is. As
            // the camera's day share falls (cine_post.rs `day_share`: the sun 2 .. -9 deg)
            // the shutter stops at 1/48 s (180 deg at 24 frames a second) and the rest of
            // the exposure comes from the sensor: ISO = 100 N^2 / (t 2^EV100). The night
            // meter (eo-sky night_photometry, `--night-photometry`) shows 9 lux at its
            // adapted key, EV100 2.52, at exposure 1.608, so ISO = 520 N^2 x exposure
            // through the model's lens (`CAM_F_NUMBER`: f/5.6 at night, f/8 by day), held
            // to a full-frame body's native 25600. A full-frame camera's own night
            // picture at ISO 12800, 1920 pixels across, carries sigma^2 = 0.0490 code +
            // 0.710 (8-bit codes) on its flat tiles from code 5 to 70: the shot part
            // follows the gain, the read part its square. The display dither is a
            // quarter of a code squared of that already; the grain carries the rest,
            // from black up, under the same fade into the highlights.
            let sensor_day = smoothstep(-9.0, 2.0, asin(clamp(look.sun.y, -1.0, 1.0)) * 57.29578);
            let sensor_lens = mix(5.6, 8.0, sensor_day);
            let sensor_night_iso = 520.0 * sensor_lens * sensor_lens * max(look.key.w * cam_state.gain, 0.0);
            let sensor_speed = clamp(100.0 * pow(max(sensor_night_iso, 100.0) / 100.0, 1.0 - sensor_day), 100.0, 25600.0) / 12800.0;
            let sensor_var = (1.922e-4 * y + 1.092e-5 * sensor_speed) * sensor_speed - 0.25 * look.post2.y * look.post2.y;
            let sensor = sqrt(max(sensor_var, 0.0)) * smoothstep(0.0, 0.015, y) * (1.0 - smoothstep(0.38, 0.74, y));
            let amp = select(cine.cam2.x * g_gain * iso * gw, max(stock * density, sensor), SF_CINEMATIC_SHADERS);
// sf:PHOTOREAL|CLEAR_WATER|SHADOW_GRAIN-
            let amp = cine.cam2.x * g_gain * sqrt(clamp(cam_state.gain, 0.5, 3.0)) * gw;
// sf:PHOTOREAL|CLEAR_WATER-
            if (SF_CINEMATIC_SHADERS) {
                let g_luma = cam_grain_4k(pos, dims, seed);
                let g_rb = cam_grain_4k(pos + vec2<f32>(17.3, 9.1), dims, seed ^ 137u);
                let grain_rgb = vec3<f32>(g_luma + 0.18 * g_rb, g_luma - 0.06 * g_rb, g_luma - 0.18 * g_rb);
                d = clamp(d + grain_rgb * amp, vec3<f32>(0.0), vec3<f32>(1.0));
            } else {
                let gval = ph_grain(vec2<i32>(pos), seed, 5u);
                d = clamp(d + vec3<f32>(gval * amp), vec3<f32>(0.0), vec3<f32>(1.0));
            }
        } else {
            let amp = cine.cam2.x * g_gain * gw;
            if (SF_CINEMATIC_SHADERS) {
                let g_luma = cam_grain_4k(pos, dims, seed);
                let g_rb = cam_grain_4k(pos + vec2<f32>(17.3, 9.1), dims, seed ^ 137u);
                let grain_rgb = vec3<f32>(g_luma + 0.18 * g_rb, g_luma - 0.06 * g_rb, g_luma - 0.18 * g_rb);
                d = clamp(d + grain_rgb * amp, vec3<f32>(0.0), vec3<f32>(1.0));
            } else {
                let gval = ph_grain(vec2<i32>(pos), seed, 5u);
                d = clamp(d + vec3<f32>(gval * amp), vec3<f32>(0.0), vec3<f32>(1.0));
            }
        }
    }
// sf:end
// sf:CLEAR_WATER-
    }
// sf:end
// sf:SHADE_TONE+
    // (`--shade-tone`) the shade's gain on the finished display: after the grain, so its noise
    // keeps its stops, and before the dither.
    let shade_gain = cam_shade_read;
    if (any(shade_gain != vec3<f32>(1.0))) {
        d = to_srgb(min(from_srgb(max(d, vec3<f32>(0.0))) * shade_gain, vec3<f32>(1.0)));
    }
// sf:end
    // Display dither: triangular, +-1 step of 8-bit (as `finish_color`).
    d = display_dither(d, pos);
    // (`EO_CAM_DEBUG=1`) the meter's state as bars along the top: the sun's energy (log2,
    // 0 .. 10), the meter's gain (log2, -4 .. +4 about the middle), its metered mean (-12 .. +2),
    // the local exposure's shadow compression (0 .. 1) and highlight compression (0 .. 2), the range's dark end
    // (EV about grey, -10 .. 0), the focus (dioptres, 0 .. 1).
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
    return finish_output(d, select(exposed, vec3<f32>(0.0), meter_overlay));
}
