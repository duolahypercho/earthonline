// (`--hyper-tonemap`, `// sf:HYPER_TONEMAP+`; CPU reference: `hyper_tonemap.rs`)
// Unified, razor-sharp global camera & sensitometric AgX tone mapper compiled
// into `look_cine_camera.wgsl` ONLY when `ShaderFeatures::hyper_tonemap` is on.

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
// (`--night-colors`) the curve on each colour's largest channel, the other two in proportion, with a
// shoulder under white: the three channels' own curves took every bright lamp, sign and floodlit
// wall to white, and its colour with it.
// `hold` (`--night-exposure`, 0..1): the night camera's shoulder starts lower and ends under white,
// so a floodlit front exposed for the street keeps its stone instead of standing blank.
fn cam_night_hue(x0: vec3<f32>, day: f32, hold: f32) -> vec3<f32> {
    let x = max(x0, vec3<f32>(0.0));
    let peak = max(x.r, max(x.g, x.b));
    if (!(peak > 1e-7)) {
        return x;
    }
    var t = cam_hyper_curve_1d(peak, day);
    let knee = mix(0.72, 0.5, hold);
    let room = mix(1.0, 0.86, hold) - knee;
    if (t > knee) {
        t = knee + room * (1.0 - exp(-(t - knee) / room));
    }
    // a source many stops over white burns out at its core, as a camera sees it; its halo (the
    // lens's bloom) keeps the colour
    // (`--night-exposure`) a strongly coloured source keeps its colour further over white: a red
    // sign stays red, not pink
    let sat = (peak - min(x.r, min(x.g, x.b))) / peak;
    return mix(x * (t / peak), vec3<f32>(t), 0.85 * smoothstep(6.0, 40.0, peak) * (1.0 - 0.7 * sat * CAM_NIGHT_EXPOSURE));
}

fn cam_hyper_tonemap(x0: vec3<f32>, day: f32) -> vec3<f32> {
    if (SF_SCENE_TONEMAP || transport_enabled(16u)) {
        return cam_luminance_curve(x0, day);
    }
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

// sf:HYPER_DAYLIGHT_SHOULDER+
// Return some of the meter's lift on a bright diffuse surface. One multiplier
// preserves graded RGB ratios. Release the correction towards intense peaks
// in exposed light, before the display curve has compressed them into white.
fn cam_daylight_shoulder(graded: vec3<f32>, exposed: vec3<f32>, gain: f32) -> vec3<f32> {
    let y = dot(graded, CAM_LW);
    let peak = max(exposed.r, max(exposed.g, exposed.b));
    if (cine.cam8.x <= 0.0 || gain <= 1.0 || y <= 0.125 || peak >= 2.16 || transport_enabled(16u)) {
        return graded;
    }
    let lift = min(log2(gain) / 2.5, 1.0);
    let body = smoothstep(-3.0, log2(2.0 / 3.0), log2(y));
    let protect = smoothstep(log2(0.72), log2(2.16), log2(max(peak, 1e-8)));
    return graded * exp2(-0.85 * cine.cam8.x * lift * body * (1.0 - protect));
}

// sf:end
// sf:HYPER_SHADE_EXPOSURE+
// Retain the luminance contrast recorded by an exposed daylight sensor below
// middle grey. A single display-linear gain preserves the graded hue. The
// grey anchor and the highlight shoulder are unchanged, and there is no
// spatially varying exposure or additive black floor.
fn cam_hyper_shade_response(graded: vec3<f32>, exposed: vec3<f32>, weight: f32) -> vec3<f32> {
    let e = dot(exposed, CAM_LW);
    let y = dot(graded, CAM_LW);
    // A bright saturated source can have low Rec.709 luminance. Fade the
    // recovery over the full range to reference white to protect HDR sources.
    let exposed_peak = max(exposed.r, max(exposed.g, exposed.b));
    if (weight <= 0.0 || e <= 0.0 || e >= 0.18 || exposed_peak >= 1.0 || y <= 0.0) {
        return graded;
    }
    let reference_y = e * (HYPER_MID_GREY / 0.18);
    let recovery = max(reference_y - y, 0.0) * weight
        * (1.0 - smoothstep(0.09, 0.18, e)) * (1.0 - smoothstep(0.18, 1.0, exposed_peak));
    let peak = max(graded.r, max(graded.g, graded.b));
    return graded * min(1.0 + recovery / y, 1.0 / peak);
}
// sf:end
/// Physical ISO-coupled luminance-only sensor noise on exposed scene-linear light:
/// clean at base ISO in daylight (~0.38 code values at middle grey), rising naturally
/// with ISO gain at twilight/night; chromaticity preserved, zero colored film-grain blotches.
fn cam_hyper_sensor_noise(x: vec3<f32>, pos: vec2<f32>, seed: u32, e: f32) -> vec3<f32> {
    let xc = max(x, vec3<f32>(0.0));
    let y = dot(xc, CAM_LW);
    if (!(y > 1e-9)) {
        return xc;
    }
    // The noise envelope is exactly zero outside its two ramps.
    let env = smoothstep(0.001, 0.012, y) * (1.0 - smoothstep(1.2, 3.2, y));
    if (transport_fast() && env == 0.0) {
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
    let hit_min = mn / max(4.0 * mx4, 1e-6);
    let hit_max = (1.0 - mx) / min(4.0 * mn4 - 4.0, -1e-6);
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
        let blur = (4.0 * ec + 2.0 * sum + dsum) / 16.0;
        // Guard high-contrast silhouettes against bright sky so poles/wires never ring.
        let sil = 1.0 - smoothstep(0.18, 0.45, (mx9 - mn9) / max(mx9, 1e-5));
        let amt = cine.cam5.y * nz * gate * sil;
        ls = clamp(ls + amt * (ec - blur), max(mn9, 0.0), min(mx9, 0.999));
    }
    let resolved = edge_luma(hdr, p, dims, e, gradient, mn, mx, ec, ls);
    let ratio = (resolved / (1.0 - resolved)) / max(lc0, 1e-9);
    return c * select(1.0, clamp(ratio, 0.5, 2.0), lc0 > 1e-9);
}

/// (`--indoor-white` without `--white-balance`) the room's balance, luminance kept.
const CAM_ROOM_WB: vec3<f32> = vec3<f32>(0.92, 1.0, 1.18);

/// (`--window-view`, window_view.rs) The gain of the region round a pixel of light `c` (at the hour's
/// exposure): what stands over the knee keeps the meter's share of its stops (`k_high`). The region's
/// luminance is the bilateral grid's at the pixel's own, so a window's bar and its street stay apart,
/// and the detail within a region keeps its contrast.
fn cam_window_view(pos: vec2<f32>, c: vec3<f32>, gain: f32) -> f32 {
    if (cine.cam7.y - 1.0 <= 0.0 || cam_state.init <= 0.5 || !(cam_state.k_high < 1.0)) {
        return 1.0;
    }
    let span = CAM_GRID_HI - CAM_GRID_LO;
    let own = clamp((log2(max(dot(c, CAM_LW), 1e-12)) - CAM_GRID_LO) / span, 0.0, 1.0);
    let columns = vec2<f32>(textureDimensions(cam_grid).xy);
    let g = textureSampleLevel(cam_grid, ph_lin, vec3<f32>(pos / (f32(CAM_CELL_PX) * columns), own), 0.0);
    let region = select(own, g.x / max(g.y, 1e-6), g.y > 1e-5);
    let over = CAM_GRID_LO + region * span + log2(max(gain, 1e-6) / 0.18) - WV_KNEE_EV;
    return exp2(max(over, 0.0) * (clamp(cam_state.k_high, 0.0, 1.0) - 1.0));
}

/// (`--room-local-exposure`) an area's print level (a fraction of the frame's median in light), the
/// stops over it that stay as they are and the share of the rest taken back, the same under it.
const CAM_LOCAL_ANCHOR: f32 = 0.3;
const CAM_LOCAL_OVER: vec2<f32> = vec2<f32>(1.5, 0.65);
const CAM_LOCAL_UNDER: vec2<f32> = vec2<f32>(2.0, 0.25);

/// The stops over 0, rounded over half a stop either side.
fn cam_local_knee(x: f32) -> f32 {
    if (x >= 0.5) {
        return x;
    }
    let t = max(x + 0.5, 0.0);
    return 0.5 * t * t;
}

/// The stops an area takes: by its own level (the bilateral grid's at the pixel's light and a slice
/// pair either side, so the two sides of an edge never share a level and a texture keeps its
/// contrast). `c` at the hour's exposure, `gain` the room's.
fn cam_room_local(pos: vec2<f32>, c: vec3<f32>, gain: f32) -> f32 {
    let span = CAM_GRID_HI - CAM_GRID_LO;
    let own = clamp((log2(max(dot(c, CAM_LW), 1e-12)) - CAM_GRID_LO) / span, 0.0, 1.0);
    let uv = pos / (f32(CAM_CELL_PX) * vec2<f32>(textureDimensions(cam_grid).xy));
    var g = vec2<f32>(0.0);
    for (var k = -1; k <= 1; k = k + 1) {
        let z = own + f32(k) * 2.0 / f32(CAM_GRID_Z);
        g = g + textureSampleLevel(cam_grid, ph_lin, vec3<f32>(uv, z), 0.0).xy * select(1.0, 2.0, k == 0);
    }
    let region = select(own, g.x / max(g.y, 1e-6), g.y > 1e-5);
    let over = CAM_GRID_LO + region * span + log2(max(gain, 1e-6) / CAM_LOCAL_ANCHOR);
    return CAM_LOCAL_UNDER.y * cam_local_knee(-over - CAM_LOCAL_UNDER.x) - CAM_LOCAL_OVER.y * cam_local_knee(over - CAM_LOCAL_OVER.x);
}

/// (`--night-exposure`) the night's shadow toe: under `CAM_NIGHT_TOE_AT` stops the curve's input
/// falls at a slope of `1 - toe` (cine_camera.wgsl meters `toe`), 3 stops of lift at most; over it,
/// lit streets, windows and lamps are untouched. Hue kept.
fn cam_night_toe(x: vec3<f32>, toe: f32) -> vec3<f32> {
    let y = dot(x, CAM_LW);
    if (!(toe > 0.001) || !(y > 0.0) || y >= 0.0625) {
        return x;
    }
    return x * min(pow(y / 0.0625, -toe), 8.0);
}

/// Complete unified hyper-real camera display pass (`--hyper-tonemap`).
/// Executes cleanly post-TAA in one pass: optical CA -> non-ringing sharpen ->
/// energy-conserving bloom (no muddy red film halation) -> daylight-anchored WB ->
/// restrained coated-prime cos^4 vignette -> single global physical exposure ->
/// restrained flare + full `--anamorphic-lens` HDR streaks -> ISO sensor noise ->
/// unified C1 sensitometric AgX + neutral-safe Oklab color -> sRGB -> dither.
// sf:ROOM_AGX+
// Scene-linear Rec.709 to display-linear sRGB. Analytic fit to Blender 5.3's
// AgX Base sRGB (Look None). Inset before the log shaper, fit the neutral
// response over -10..+6.5 EV about 18% grey, undo the 2.4 display encoding,
// then restore chroma. No creative look or second highlight shoulder.
fn cam_room_agx(rgb: vec3f) -> vec3f {
    let inset = mat3x3f(
        vec3f(.557302, .118294, .094532),
        vec3f(.344853, .756902, .187597),
        vec3f(.097845, .124804, .717871));
    let outset = mat3x3f(
        vec3f(1.889731, -.228642, -.197845),
        vec3f(-.739178, 1.286297, -.253891),
        vec3f(-.150553, -.057655, 1.451736));
    let ev = log2(max(inset * rgb, vec3f(1e-8)) / .18);
    let t = clamp((ev + 1.75) / 8.25, vec3f(-1.), vec3f(1.));
    let u = t * t;
    let even = ((((1.504877 * u - 4.536430) * u + 5.332276) * u - 3.176278) * u + 1.100676) * u + .276704;
    let odd = ((((1.774948 * u - 5.153290) * u + 5.458359) * u - 2.341468) * u - .036502) * u + .799621;
    return saturate(outset * pow(saturate(even + t * odd), vec3f(2.4)));
}

// Resolve stores radial distance + 2 in A. Use the air pass's room union,
// including open interior doors. Leave the view through the glass alone.
fn cam_room_surface(pos: vec2f, dims: vec2f, depth: f32) -> bool {
    if (ra.count.x < .5 || depth < 2. || depth >= 65000.) { return false; }
    let ndc = (pos / dims * 2. - 1.) * vec2f(1., -1.);
    let w = look.inv_view_proj * vec4f(ndc, 1., 1.);
    let reach = ra_reach(normalize(w.xyz / w.w));
    return depth - 2. <= reach + .05;
}
// sf:end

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
    // (128: an indoor meter opens by 6.6 stops, indoor_meter.rs)
    var g_exp = select(1.0, clamp(cam_state.gain, 0.015625, 128.0), cam_state.init > 0.5 && cam_state.gain > 0.0 && cam_state.gain == cam_state.gain);
    // an eye in a room (indoor_meter.rs: its reach lifts `cam0.z` far over the street's): 0..1,
    // by degrees through a doorway
    let indoors = smoothstep(2.6, 5.0, cine.cam0.z);
    // (`--sun-exposure`, `more2.y`) with the sun up a photographer exposes for what the sun lights,
    // not for the shade: a frame that is mostly shade was lifted a stop and more, and its sky went
    // white. A gain of several stops is an interior's and stays.
    if (skyu.more2.y > 0.0) {
        let sun_up = skyu.more2.y * smoothstep(0.0, 0.09, skyu.atmo.y) * (1.0 - indoors);
        // held near the hour's out of doors; a frame that is mostly dark (a doorway, an arcade:
        // gains of 2 to 8 stops over) keeps its lift, without a step anywhere between
        let ev = log2(max(g_exp, 1e-6));
        let held = min(ev, mix(0.263, max(ev, 0.263), smoothstep(1.0, 3.0, ev)));
        g_exp = mix(g_exp, exp2(held), sun_up);
        // toward a low sun the sky is what is exposed for: unstopped, it stood white a third of
        // the frame wide (1.5 stops down, none past 65 degrees from the sun or with it over 20)
        let facing = smoothstep(0.42, 0.92, dot(normalize(skyu.cam_fwd.xyz), normalize(skyu.atmo.xyz)));
        let low = 1.0 - smoothstep(0.2, 0.35, skyu.atmo.y);
        g_exp = g_exp * exp2(-1.5 * facing * low * sun_up);
    }
    // Keep the meter's full range in dark interiors. Its gain already
    // adapts across the threshold so no per-surface exposure split is needed.
    if (AGX_ACTIVE && cine.cam10.x > 0. && cam_state.init > .5 && cam_state.gain > 0.) {
        g_exp = mix(g_exp, clamp(cam_state.gain, .015625, 16384.), clamp(cine.cam10.x, 0., 1.));
    }
    let e_exp = e0 * g_exp;

    // 1. Razor-sharp edge-guarded RCAS + micro-clarity (skipped inside DoF blur).
    let sharp_s = select(CAM_SHARPEN, cine.cam5.w, SF_CAM_SHARPEN);
    let blur = smoothstep(0.6, 1.5, coc0);
    if (!transport_fast() || blur < 1.0) {
        c = mix(cam_hyper_sharpen(vec2<i32>(pos), c, e_exp, sharp_s), c, blur);
    }

    // 2. Energy-conserving optical bloom (no muddy red 35mm halation wash).
    if (skyu.bloom.w > 0.5 && !(SF_PHOTO_MODE && cine.bloom.y > 0.5)) {
        let uv = pos / dims;
        let b = max(textureSampleLevel(bloom_tex, ph_lin, uv, 0.0).rgb, vec3<f32>(0.0));
        let g_bloom = clamp(g_exp, 0.0625, 16.0);
        let part = cam_bloom_part_room(c, e0 * g_bloom, e0 * clamp(cam_state.gain, 0.015625, 16384.0), cine.cam10.x);
        c = max(c - part, vec3<f32>(0.0)) + b;
        // (`--night-colors`) the damp night air round a lit city spreads each bright source a
        // little more than the lens does: the halos of the towers' tops and the lit avenues (not
        // for a camera down among the lamps)
        if (skyu.fog2.z > 0.0) {
            c += b * (0.6 * skyu.fog2.z * sky_dark_weight(skyu.atmo.y) * (1.0 - skyu.fog2.w) * (1.0 - clamp(cine.cam10.x, 0.0, 1.0)));
        }
    }

    // 3. Daylight-anchored physical white balance (`cine.cam7.w` blends gentle AWB strictly at clear midday
    //    so golden-hour warmth and night tungsten/LED separation remain 100% intact).
    var wbg = vec3<f32>(1.0);
    if (SF_CAM_WB && cam_state.wb_ok > 0.5 && (cine.cam7.w > 0.001 || cine.cam7.x > 1.0)) {
        let est = vec3<f32>(cam_state.wb_r, cam_state.wb_g, cam_state.wb_b);
        let awb = clamp(est, vec3<f32>(0.85), vec3<f32>(1.18));
        wbg = mix(vec3<f32>(1.0), awb, clamp(cine.cam7.w, 0.0, 0.35));
        // (`--indoor-white`) in a room, the whole balance the camera took (cine_camera.wgsl holds it in its limit)
        wbg = mix(wbg, clamp(est, vec3<f32>(0.5), vec3<f32>(2.0)), clamp(cine.cam7.x - 1.0, 0.0, 1.0));
        c = c * wbg;
    }
    // (`--indoor-white` without `--white-balance`) nothing measures the room's light, so the room
    // takes one balance, by the share the eye is in it: what CIECAM02's adaptation leaves of a
    // 3000 K lamp (indoor_white.rs, 0.6 of the cast), eased for the daylight through the windows.
    // A lamp-lit white stands near (1, 0.85, 0.65), a window-lit one a little cool.
    // (`--room-exposure`) the room's measured balance, between its daylight and its lamps,
    // in place of the fixed one
    let room_w = clamp(cine.cam10.x, 0.0, 1.0);
    if (!SF_CAM_WB && room_w > 0.0 && cam_state.wb_ok > 0.5) {
        wbg = mix(vec3<f32>(1.0), vec3<f32>(cam_state.wb_r, cam_state.wb_g, cam_state.wb_b), room_w);
        c = c * wbg;
    } else if (!SF_CAM_WB && cine.cam7.x > 1.0) {
        wbg = mix(vec3<f32>(1.0), CAM_ROOM_WB, clamp(cine.cam7.x - 1.0, 0.0, 1.0));
        c = c * wbg;
    }
    // After dark it is the room's lamps' (`cam12.zw`, indoor_white.rs), in place of whichever
    // balance ran above: by the picture's own colours the paint would be taken for the light.
    let lamps_w = select(0.0, room_w * smoothstep(0.0, 6.0, -degrees(asin(clamp(skyu.atmo.y, -1.0, 1.0)))), cine.cam12.z > 0.0);
    if (lamps_w > 0.0) {
        var g = vec3<f32>(1.0, cine.cam12.z, cine.cam12.w);
        // the room's own excess over that (cine_camera.wgsl, in `lo`), green taking under half
        let extra = clamp(cam_state.lo, 0.0, 1.2);
        g = g * vec3<f32>(1.0, exp2(0.45 * extra), exp2(extra));
        g = g / dot(g, CAM_LW);
        let to = mix(wbg, g, lamps_w);
        c = c * to / max(wbg, vec3<f32>(1e-4));
        wbg = to;
    }
    // (`--low-sun-balance`, natural_sky.rs) on surfaces (the sky's alpha is 65504) a camera's
    // preset while the sun is low: this path left a golden hour's cast whole.
    if (skyu.extra2.w > 0.0 && centre.a < 60000.0) {
        let sun_wb = mix(vec3<f32>(1.0), skyu.extra2.xyz, skyu.extra2.w);
        wbg = wbg * sun_wb;
        c = c * sun_wb;
    }

    // (`--night-colors`, natural_sky.rs) a night camera: the frame was exposed for a lit street as
    // the eye adapts, and a picture of a city at night is a long exposure: 2.7 stops more once the
    // sky is dark, so walls, hills and the sky's glow are there beside the lamps (the hue-keeping
    // curve below holds the windows and floodlit walls off flat white)
    if (skyu.fog2.z > 0.0) {
        // (`fog2.w`: the camera stands by a lit street) the picture is of lamp-lit ground, not of
        // a dark city from above, and takes 1.9 stops less: at the full lift the road was near
        // white where a night street photograph holds it at about 0.01 (sky_resolve.wgsl gives the
        // sky back what this takes)
        // (a room has its own meter: none of the street camera's long exposure there)
        // the night meter holds the exposure (cine_camera.wgsl `cam_night_hold`): no second lift
        // after it, so this one is for twilight only
        let held_night = smoothstep(2.0, 6.0, -degrees(asin(clamp(skyu.atmo.y, -1.0, 1.0))));
        c = c * exp2((2.7 - 1.9 * skyu.fog2.w) * skyu.fog2.z * sky_dark_weight(skyu.atmo.y) * (1.0 - room_w) * (1.0 - held_night));
    }

    // 4. Restrained coated-prime cos^4 optical falloff (~10% at 16:9 corners).
    let tf = vec2<f32>(skyu.cluster.z * skyu.cluster.w, skyu.cluster.z);
    let a = (pos / dims * 2.0 - 1.0) * tf;
    let c2 = 1.0 / (1.0 + dot(a, a));
    let vig = 1.0 - HYPER_VIGNETTE * (1.0 - c2 * c2);
    c = c * vig;

    // 5. Single global physical exposure (no local bilateral shadow lift, no veiling floor),
    //    but for the street through a room's window (`--window-view`).
    var x = c * e_exp;
    if (!AGX_ACTIVE) {
        x = c * (e_exp * cam_window_view(pos, c * e0, g_exp));
    }
    // (`--room-local-exposure`) out of doors at a door, as it does in the room (`cam10.w`: the
    // wall beside it is held down), else its share (0 unless the lab asks)
    let local_out = max(cine.cam12.y, clamp(cine.cam10.w, 0.0, 1.0));
    if (!AGX_ACTIVE && cine.cam12.x > 0.0 && local_out > 0.0 && room_w < 1.0) {
        x = x * exp2(cine.cam12.x * local_out * (1.0 - room_w) * cam_room_local(pos, c * e0, g_exp));
    }
    // (`--room-exposure`, `cam10.w`) at a door the dark seen through it is lifted, the mirror of
    // `--window-view`: by the light of the neighbourhood (four taps 6 px off), so the contrast
    // inside is kept, and only in the middle of the frame
    if (!AGX_ACTIVE && cine.cam10.w > 0.0) {
        let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
        let p = vec2<i32>(pos);
        let most = vec2<i32>(textureDimensions(hdr)) - 1;
        var near = 0.0;
        for (var k = 0; k < 4; k = k + 1) {
            let off = vec2<i32>(select(-6, 6, (k & 1) == 1), select(-6, 6, k > 1));
            near = near + 0.25 * dot(max(textureLoad(hdr, clamp(p + off, vec2<i32>(0), most), 0).rgb, vec3<f32>(0.0)), lw);
        }
        let dark = 1.0 - smoothstep(-4.5, -2.0, log2(max(near * e_exp, 1e-9)));
        let middle = 1.0 - smoothstep(0.7, 1.2, length((pos / dims - vec2<f32>(0.5)) / vec2<f32>(0.3, 0.45)));
        x = x * exp2(cine.cam11.y * clamp(cine.cam10.w, 0.0, 1.0) * dark * middle);
    }

    if (!AGX_ACTIVE && CAM_NIGHT_EXPOSURE > 0.0 && cam_state.init > 0.5) {
        x = cam_night_toe(x, clamp(1.0 - cam_state.k_shadow, 0.0, 1.0) * (1.0 - room_w));
    }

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

    // Apply AgX to the whole exposed frame, including sky and glass.
    // Hyper's daylight sensor was calibrated for stronger colour separation.
    // Fit in scene-linear light to the existing sun, shade and sky responses.
    // The rows sum to one. Neutrals only get the 0.22 EV offset measured
    // in the daylight comparison. Both corrections fade at doors and dusk.
    if (AGX_ACTIVE) {
        let light = cam_daylight(look.sun.y) * (1.0 - room_w);
// sf:NEUTRAL_AGX+
        // The scene and Blender's AgX input are already linear Rec.709.
        // Keep the scalar exposure, with no second colour transform.
        let sensor = x * exp2(.22 * light);
// sf:NEUTRAL_AGX-
        let daylight_ccm = mat3x3f(vec3f(1.51, -.08, -.08),
                                   vec3f(-.22, 1.13, -.30),
                                   vec3f(-.29, -.05, 1.38));
        // The previous daylight camera separated blues more strongly.
        // A symmetric gain clips the blue channel in warm sunlit colours.
        let blue = max(0., x.b - max(x.g, x.r));
        let calibrated = daylight_ccm * x + vec3f(0., 0., 1.16 * blue);
        let sensor = mix(x, calibrated, light) * exp2(.22 * light);
// sf:end
        return finish_agx(max(sensor, vec3f(0.)), pos);
    }

    // 8. One display transform for the resolved HDR scene and optical effects.
    let day = cam_daylight(look.sun.y);
// sf:HYPER_SHADE_EXPOSURE|HYPER_DAYLIGHT_SHOULDER-
    var d = to_srgb(cam_hyper_tonemap(x, day));
// sf:HYPER_SHADE_EXPOSURE&!HYPER_DAYLIGHT_SHOULDER+
    var d = to_srgb(cam_hyper_shade_response(cam_hyper_tonemap(x, day), x, cine.cam8.y));
// sf:HYPER_DAYLIGHT_SHOULDER+
    var graded = cam_hyper_tonemap(x, day);
// sf:HYPER_DAYLIGHT_SHOULDER&HYPER_SHADE_EXPOSURE+
    graded = cam_hyper_shade_response(graded, x, cine.cam8.y);
// sf:HYPER_DAYLIGHT_SHOULDER+
    var d = to_srgb(cam_daylight_shoulder(graded, x, g_exp));
// sf:end
    // (`--night-exposure`: from the sun 2 deg under, all of it at 6, as the meter's night rule)
    let night_e = CAM_NIGHT_EXPOSURE * smoothstep(2.0, 6.0, -degrees(asin(clamp(skyu.atmo.y, -1.0, 1.0))));
    let hue_w = max(skyu.fog2.z * sky_dark_weight(skyu.atmo.y), night_e);
    if (hue_w > 0.0) {
        d = mix(d, to_srgb(cam_night_hue(x, day, night_e)), hue_w);
    }

    // (`--room-exposure`) the room as a photographer prints it: the meter's own gain (past the
    // display's limit: a dim room's walls are read a thousandfold up) on the room's curve, in
    // place of the whole street camera, `--window-view`'s held street too (it printed the view at
    // mid tones, a poster in the window): four stops over the walls is near white.
    if (room_w > 0.0 && cam_state.init > 0.5 && cam_state.gain > 0.0) {
        var xr = max(c * (e0 * clamp(cam_state.gain, 0.015625, 16384.0)), vec3<f32>(0.0));
        if (cine.cam12.x > 0.0) {
            xr = xr * exp2(cine.cam12.x * cam_room_local(pos, c * e0, clamp(cam_state.gain, 0.015625, 16384.0)));
        }
// sf:ROOM_AGX+
        if (cam_room_surface(pos, dims, centre.a)) {
            // The meter targets a display median of .1005 at night and .151
            // by day. Re-key the input to AgX at those same points without
            // moving exposure for any pixel beyond the window. EV100 held
            // manually is already in scene-linear units.
            let daylight = smoothstep(-6., 0., degrees(asin(clamp(skyu.atmo.y, -1., 1.))));
            let patch_share = clamp(1. - cam_state.k_shadow, 0., 1.);
            let key = mix(mix(.443, .453, patch_share), mix(.475, .484, patch_share), daylight);
            d = mix(d, to_srgb(cam_room_agx(xr * select(key, 1., cine.cam10.y > 0.))), room_w);
        } else {
// sf:end
        // over 1 (about three stops over the walls) the shoulder takes the light at 0.7 of its
        // stops: a sunlit rug keeps its pattern, and only the glass goes near white
        // the view out of a window (well over the walls, past the sun patches) is held down by
        // `cam11.z` stops more: read, and still clearly brighter than the room
        xr = xr * exp2(-cine.cam11.z * smoothstep(3.0, 8.0, dot(xr, vec3<f32>(0.2126, 0.7152, 0.0722))));
        xr = select(xr, pow(xr, vec3<f32>(0.7)), xr > vec3<f32>(1.0));
        // with a sun patch in the room the print's toe is eased (0.27 to 0.17: at most half a
        // stop in the deep shadows), so the shade beside the sun keeps its things
        let toe = mix(0.27, 0.17, clamp(1.0 - cam_state.k_shadow, 0.0, 1.0));
        var printed = vec3<f32>(cam_room_curve(xr.r, toe), cam_room_curve(xr.g, toe), cam_room_curve(xr.b, toe));
        // near white the colour leaves, as on film
        let py = dot(printed, vec3<f32>(0.2126, 0.7152, 0.0722));
        printed = mix(printed, vec3<f32>(py), 0.4 * smoothstep(0.6, 0.95, py));
        d = mix(d, to_srgb(printed), room_w);
// sf:ROOM_AGX+
        }
// sf:end
    }

    // 9. Triangular display dither (+-1 step of 8-bit) to prevent dark-toe and sky banding.
    d = display_dither(d, pos);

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
