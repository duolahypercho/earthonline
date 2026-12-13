// (`--lens-flare`, camera track) the lens's diffraction spikes from the frame's
// point sources. Composed into the camera model's post pass only with the
// switch (cine_post.rs `shader_source`; a stub `cam_spikes` stands in without
// it), after the meter's list (`cam_stars`, cine_camera.wgsl `cam_find_source`)
// and cine_post.rs's `CAM_FLARE_*` constants.

/// The spikes at `pos` (exposed scene units, added before the curve): for each
/// of the meter's sources (its centre, the spikes' intensity at the core, their
/// drawn length, its colour at unit luminance), six spikes along three axes
/// (a hexagonal aperture's three pairs of edges, turned `CAM_FLARE_ANGLE`), a
/// pixel wide at the core and fanning out (`CAM_FLARE_WIDTH`; their energy along a
/// unit of length kept as they widen), falling as (r0 / (r0 + r))^p; each colour
/// at its own wavelength's scale (`CAM_FLARE_DISPERSION`: the long red reaches
/// furthest, a spike's tip warms), tapered over the last 60 % of the drawn
/// length (it fades out, it is not cut). A source further than its length is
/// skipped at the cost of one test.
fn cam_spikes(pos: vec2<f32>, dims: vec2<f32>) -> vec3<f32> {
    let n = min(cam_stars.count, CAM_FLARE_SOURCES);
    if (n == 0u) {
        return vec3<f32>(0.0);
    }
    let px = dims.y / 1080.0;
    if (SF_ANAMORPHIC_LENS) {
        var acc = vec3<f32>(0.0);
        for (var i = 0u; i < n; i = i + 1u) {
            let a = cam_stars.s[2u * i];
            let src_col = cam_stars.s[2u * i + 1u].rgb;
            let d = pos - a.xy;
            let len_x = clamp(a.w * 2.8, 36.0 * px, ANA_POINT_STREAK_MAX_PX * px);
            if (abs(d.x) <= len_x + 2.0 * px && abs(d.y) <= 18.0 * px) {
                let along = abs(d.x) / px;
                let across = abs(d.y) / px;
                let len_n = max(len_x / px, 1.0);
                let wing = clamp(along / len_n, 0.0, 1.0);
                let wy = 1.08 + 0.0045 * along;
                let prof_y = exp(-(across * across) / (wy * wy)) + 0.20 * exp(-(across * across) / (7.84 * wy * wy));
                let sum_c = max(src_col.r + src_col.g + src_col.b, 1e-4);
                let warmth = clamp((src_col.r - src_col.b) / sum_c, -1.0, 1.0);
                let disp = mix(vec3<f32>(0.93, 1.0, 1.08), vec3<f32>(1.06, 1.0, 0.92), smoothstep(0.08, 0.34, warmth));
                let r_ch = vec3<f32>(along) / disp;
                let f_core = exp(-r_ch / (0.16 * len_n));
                let f_tail = exp(-r_ch / (0.46 * len_n));
                let taper = 1.0 - smoothstep(0.48, 1.0, wing);
                let streak_w = (0.58 * f_core + 0.42 * f_tail) * (prof_y * taper);
                let r_core = length(d) / px;
                let core_glint = exp(-(r_core * r_core) / 14.0) * 0.22;
                let tint = ana_streak_tint(src_col, wing);
                let raw_s = tint * streak_w * (a.z * ANA_POINT_STREAK_GAIN) + src_col * (core_glint * min(a.z, 1.5) * 0.16);
                acc = acc + raw_s / (vec3<f32>(1.0) + raw_s / ANA_POINT_STREAK_CAP);
            }
            if (a.z > ANA_GHOST_MIN_AMP) {
                let suv = a.xy / dims;
                let axis = vec2<f32>(0.5) - suv;
                let g_amp = min(a.z - ANA_GHOST_MIN_AMP, 1.6) * ANA_POINT_GHOST_GAIN;
                let g_tint0 = mix(ana_streak_tint(src_col, 0.75), vec3<f32>(0.52, 0.86, 1.15), 0.35);
                let g_tint1 = mix(ana_streak_tint(src_col, 0.85), vec3<f32>(1.08, 0.68, 0.46), 0.40);
                acc = acc + ana_oval_ghost(pos, (suv + axis * 1.32) * dims, 26.0 * px, g_tint0) * g_amp;
                acc = acc + ana_oval_ghost(pos, (suv + axis * 1.88) * dims, 15.0 * px, g_tint1) * (g_amp * 0.78);
            }
        }
        return select(acc, vec3<f32>(0.0), any(acc != acc));
    }
    let r0 = CAM_FLARE_SPIKE.z;
    var acc = vec3<f32>(0.0);
    for (var i = 0u; i < n; i = i + 1u) {
        let a = cam_stars.s[2u * i];
        let d = pos - a.xy;
        if (max(abs(d.x), abs(d.y)) > a.w + 2.0 * px) {
            continue;
        }
        var sp = vec3<f32>(0.0);
        for (var k = 0; k < 3; k = k + 1) {
            let ang = CAM_FLARE_ANGLE + f32(k) * 1.0471976;
            let dir = vec2<f32>(cos(ang), sin(ang));
            let along = abs(dot(d, dir)) / px;
            let across = abs(dot(d, vec2<f32>(-dir.y, dir.x))) / px;
            let w = CAM_FLARE_WIDTH.x + CAM_FLARE_WIDTH.y * along;
            let prof = exp(-(across * across) / (w * w)) / w;
            let r = vec3<f32>(along) / CAM_FLARE_DISPERSION;
            let f = pow(vec3<f32>(r0) / (vec3<f32>(r0) + r), vec3<f32>(CAM_FLARE_SPIKE.y)) / CAM_FLARE_DISPERSION;
            let taper = 1.0 - smoothstep(0.4, 1.0, along * px / max(a.w, 1e-3));
            sp = sp + f * (prof * taper);
        }
        acc = acc + cam_stars.s[2u * i + 1u].rgb * sp * a.z;
    }
    return select(acc, vec3<f32>(0.0), any(acc != acc));
}
