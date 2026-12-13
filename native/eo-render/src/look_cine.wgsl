// The cinematic look's post pass (`--look cinematic`, stage L1; eo-render
// cine_post.rs lists the steps; CPU reference eo-look
// `cinematic::grade::cinematic_display_lut`). Composed after photo.rs's
// shader (look_common's `Look` and `Sky`, look_finish.wgsl's helpers, the
// photo finish's constants and functions: its lens, fall-off and noise are
// used when the photo finish is on, `photo.lens.x` >= 1) and cine_post.rs's
// constants (`CN_*`). Its own pipeline, made only under the look: the default
// post pass and the photo pass are untouched.

@group(0) @binding(6) var cine_lut: texture_3d<f32>;
@group(0) @binding(7) var cine_samp: sampler;
@group(0) @binding(8) var<uniform> cine: Cine;
// (`Cine` is cine_post.rs `CINE_STRUCT_WGSL`.)

/// The tone curve (eo-look `grade::curve`): scene value -> display linear.
fn cn_curve(x: f32) -> f32 {
    if (!(x > 0.0)) {
        return 0.0;
    }
    if (x < CN_X0) {
        return CN_Y0 * pow(x / CN_X0, CN_TOE_POWER);
    }
    if (x < CN_X1) {
        return CN_Y0 + CN_SLOPE * (x - CN_X0);
    }
    return 1.0 - (1.0 - CN_Y1) * exp(-CN_RATE * (x - CN_X1));
}

/// The tone on a colour (eo-look `grade::tone`): the brightest channel on the
/// curve, the ratios kept, toward white once near or past the white point.
fn cn_tone(x0: vec3<f32>) -> vec3<f32> {
    let x = clamp(x0, vec3<f32>(0.0), vec3<f32>(CN_MAX_X));
    let n = max(max(x.r, x.g), x.b);
    if (n <= 1e-10) {
        return vec3<f32>(0.0);
    }
    let t = cn_curve(n);
    let a = smoothstep(CN_WHITEN_EV0, CN_WHITEN_EV1, log2(n / CN_WHITE_X));
    let q = x * (t / n);
    return q + (vec3<f32>(t) - q) * a;
}

/// A pixel's bright part as the bloom's prefilter takes it (sky_bloom.wgsl
/// `bl_tap`'s ceiling, `bloom_prefilter`'s cap and threshold), so the share
/// the pyramid spreads is taken off the pixel it came from.
fn cn_bright(c: vec3<f32>) -> vec3<f32> {
    let th = skyu.bloom.x;
    let cap = th * skyu.bloom_w2.y;
    let m = max(c.r, max(c.g, c.b));
    var b = c * (cap / max(m, cap));
    let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
    b = b * min(1.0, 16.0 * th / max(dot(b, lw), 1e-6));
    return b * smoothstep(th, th + skyu.bloom.y * th, dot(b, lw));
}

// The radiance probe's read-back under the cinematic look (EO_AO_DEBUG >= 10,
// look_light.wgsl `lk_probe`): look_camera.wgsl `cam_probe_encode`'s encoding
// (eo-look `probe::LOG2_MIN`, `probe::LOG2_SPAN` must match; cine_post.rs's
// tests hold the two copies equal) of the raw scene texel, before the bloom,
// exposure, white balance, camera model and grade, so a per-term colour reads
// back in the play look too.
fn cn_probe_encode(radiance: vec3<f32>) -> vec3<f32> {
    return clamp((log2(max(radiance, vec3<f32>(1e-9))) + 14.0) / 18.0, vec3<f32>(0.0), vec3<f32>(1.0));
}

/// (`--rcas`, `SF_RCAS`) standalone robust contrast-adaptive sharpen on range-compressed
/// exposed luminance before bloom & tone-map (preserves chromaticity, zero ringing, gated off
/// in flat gradients so clear skies stay clean).
fn cn_rcas(p: vec2<i32>, c: vec3<f32>, e: f32) -> vec3<f32> {
    let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
    let dims = vec2<i32>(textureDimensions(hdr));
    let lc0 = dot(c, lw) * e;
    let ec = lc0 / (1.0 + lc0);
    let o = array<vec2<i32>, 4>(vec2<i32>(0, -1), vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, 1));
    var mn4 = 1.0;
    var mx4 = 0.0;
    var sum = 0.0;
    for (var k = 0; k < 4; k = k + 1) {
        let v = max(textureLoad(hdr, clamp(p + o[k], vec2<i32>(0), dims - 1), 0).rgb, vec3<f32>(0.0));
        let l0 = dot(v, lw) * e;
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
    let gate = smoothstep(0.012, 0.05, (mx - mn) / max(mx, 1e-5));
    let lobe = max(-0.1875, min(max(-hit_min, hit_max), 0.0)) * 0.70710678 * nz * gate;
    let ls = clamp((lobe * sum + ec) / (4.0 * lobe + 1.0), 0.0, 0.999);
    let ratio = (ls / (1.0 - ls)) / max(lc0, 1e-9);
    return c * select(1.0, clamp(ratio, 0.5, 2.0), lc0 > 1e-9);
}

@fragment
fn cine_fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(hdr));
    if (look.ao_params.z > 9.5) {
        var p = cn_probe_encode(max(textureLoad(hdr, vec2<i32>(pos.xy), 0).rgb, vec3<f32>(0.0)));
        if (look.post2.z > 0.5) {
            p = from_srgb(p);
        }
        return vec4<f32>(p, 1.0);
    }
    // (`--cine-camera`) the camera model (look_cine_camera.wgsl; compiled out without it).
    if (SF_CAMERA && cine.cam0.w > 0.5) {
        return cine_camera(pos.xy, dims);
    }
    let lens = photo.lens.x >= 1.0;
    var c: vec3<f32>;
    if (lens) {
        c = ph_lens(pos.xy, dims);
    } else {
        c = textureLoad(hdr, vec2<i32>(pos.xy), 0).rgb;
    }
    if (any(c != c)) {
        c = vec3<f32>(0.0);
    }
    c = clamp(c, vec3<f32>(0.0), vec3<f32>(65504.0));
    if (SF_RCAS && (u32(look.fog_color.w + 0.5) & 4u) != 0u) {
        c = cn_rcas(vec2<i32>(pos.xy), c, max(look.key.w, 1e-6));
    }
    // the bloom, energy kept: the pixel gives up the share of its bright part
    // the pyramid spreads (the levels' weights sum to that share, sky.rs).
    // (`bloom.w` its share: under 1 where the playable house's source lens takes the view;
    // photo mode's output carries the bloom already, added the same way: photo_mode.wgsl)
    if (skyu.bloom.w > 0.0 && !(SF_PHOTO_MODE && cine.bloom.y > 0.5)) {
        let uv = pos.xy / dims;
        let b = max(textureSampleLevel(bloom_tex, ph_lin, uv, 0.0).rgb, vec3<f32>(0.0));
        let part = cine.bloom.x * cn_bright(c);
        if (SF_CINEMATIC_SHADERS) {
// sf:PHOTOREAL|OPTICS_PBR_ALL+
            let r_uv = vec2<f32>(dims.y / max(dims.x, 1.0), 1.0) * (2.0 / 1080.0);
            let b_wide = 0.25 * (
                max(textureSampleLevel(bloom_tex, ph_lin, uv + vec2<f32>(r_uv.x, r_uv.y), 0.0).rgb, vec3<f32>(0.0)) +
                max(textureSampleLevel(bloom_tex, ph_lin, uv + vec2<f32>(-r_uv.x, r_uv.y), 0.0).rgb, vec3<f32>(0.0)) +
                max(textureSampleLevel(bloom_tex, ph_lin, uv + vec2<f32>(r_uv.x, -r_uv.y), 0.0).rgb, vec3<f32>(0.0)) +
                max(textureSampleLevel(bloom_tex, ph_lin, uv + vec2<f32>(-r_uv.x, -r_uv.y), 0.0).rgb, vec3<f32>(0.0))
            );
            let ex_hal = max(mix(b, b_wide, 0.50) - part, vec3<f32>(0.0));
            let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
            let e = max(look.key.w, 1e-6);
            let ex_hal_y = dot(ex_hal, lw) * e;
            let hal_gate = smoothstep(0.12, 0.46, ex_hal_y);
            let dark_edge = 1.0 - smoothstep(0.18, 0.92, dot(c, lw) * e);
            let hal = vec3<f32>(1.0, 0.28, 0.06) * (min(ex_hal_y * 0.11 * hal_gate * dark_edge, 0.095) / e);
            c = max(c - skyu.bloom.w * part, vec3<f32>(0.0)) + skyu.bloom.w * (b + hal);
// sf:PHOTOREAL|OPTICS_PBR_ALL-
            let excess = max(b - part, vec3<f32>(0.0));
            let r_uv = vec2<f32>(dims.y / max(dims.x, 1.0), 1.0) * (2.8 / 1080.0);
            let b_wide = 0.25 * (
                max(textureSampleLevel(bloom_tex, ph_lin, uv + vec2<f32>(r_uv.x, r_uv.y), 0.0).rgb, vec3<f32>(0.0)) +
                max(textureSampleLevel(bloom_tex, ph_lin, uv + vec2<f32>(-r_uv.x, r_uv.y), 0.0).rgb, vec3<f32>(0.0)) +
                max(textureSampleLevel(bloom_tex, ph_lin, uv + vec2<f32>(r_uv.x, -r_uv.y), 0.0).rgb, vec3<f32>(0.0)) +
                max(textureSampleLevel(bloom_tex, ph_lin, uv + vec2<f32>(-r_uv.x, -r_uv.y), 0.0).rgb, vec3<f32>(0.0))
            );
            let ex_hal = max(mix(b, b_wide, 0.65) - part, vec3<f32>(0.0));
            let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
            let e = max(look.key.w, 1e-6);
            let ex_y = dot(excess, lw) * e;
            let ex_hal_y = dot(ex_hal, lw) * e;
            let gate = smoothstep(0.01, 0.09, ex_y);
            let hal_gate = smoothstep(0.01, 0.09, ex_hal_y);
            let dark_edge = 1.0 - smoothstep(0.25, 1.35, dot(c, lw) * e);
            let hal = vec3<f32>(1.0, 0.30, 0.08) * (min(ex_hal_y * 0.30 * hal_gate * dark_edge, 0.28) / e);
            c = max(c - skyu.bloom.w * part, vec3<f32>(0.0)) + skyu.bloom.w * (b + excess * (0.35 * gate) + hal);
// sf:end
        } else {
            c = max(c - skyu.bloom.w * part, vec3<f32>(0.0)) + skyu.bloom.w * b;
        }
    }
    if (lens) {
        // the photo finish's residual fall-off (eo-look `tone::vignette_gain`).
        let a = (pos.xy / dims * 2.0 - 1.0) * photo.view.xy;
        let c2 = 1.0 / (1.0 + dot(a, a));
        c = c * (1.0 - photo.lens.w * (1.0 - c2 * c2));
    }
    var x = c * look.key.w;
    if (lens) {
        x = ph_noise(x, vec2<i32>(pos.xy));
    }
    var d = to_srgb(cn_tone(x));
    // the hour's grade (cine_post.rs bakes the table when the hour or the weather moves it).
    d = textureSampleLevel(cine_lut, cine_samp, d * cine.grade.y + vec3<f32>(cine.grade.z), 0.0).rgb;
    let cu = pos.xy / dims - 0.5;
    d = clamp(d * (1.0 - smoothstep(0.12, 0.5, dot(cu, cu)) * cine.grade.x), vec3<f32>(0.0), vec3<f32>(1.0));
    // Display dither: triangular, +-1 step of 8-bit (as `finish_color`).
    let amp = look.post2.y;
    let n = hash(pos.xy, look.post2.w) + hash(pos.yx * 1.31, look.post2.w + 3.7) - 1.0;
    d = clamp(d + vec3<f32>(n * amp), vec3<f32>(0.0), vec3<f32>(1.0));
    if (look.post2.z > 0.5) {
        d = from_srgb(d);
    }
    return vec4<f32>(d, 1.0);
}
