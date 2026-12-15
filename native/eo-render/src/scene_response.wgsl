// Shared by the cinematic camera and the submerged view. Input is exposed linear Rec. 709.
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
    // Daylight has exactly zero specular lift across the entire frame.
    var u = u0;
    if (!transport_fast() || night != 0.0) {
        let sp_nu = cam_hyper_softplus((u0 - HYPER_NIGHT_SPEC_KNEE) / HYPER_NIGHT_SPEC_WIDTH);
        u += HYPER_NIGHT_SPEC_BOOST * night * HYPER_NIGHT_SPEC_WIDTH * (sp_nu - HYPER_NIGHT_SPEC_SP0);
    }

    let mid = mix(HYPER_MID_SLOPE.x, HYPER_MID_SLOPE.y, day);
    let deep = mix(HYPER_DEEP_SLOPE.x, HYPER_DEEP_SLOPE.y, day);
    let sp_tu = cam_hyper_softplus((u - HYPER_TOE_PIVOT) / HYPER_TOE_WIDTH);
    let sp_du = cam_hyper_softplus((u - HYPER_DEEP_PIVOT) / HYPER_DEEP_WIDTH);
    let u_s = deep * u
        + (HYPER_TOE_SLOPE - deep) * HYPER_DEEP_WIDTH * (sp_du - HYPER_DEEP_SP0)
        + (mid - HYPER_TOE_SLOPE) * HYPER_TOE_WIDTH * (sp_tu - HYPER_TOE_SP0);
    let y = HYPER_MID_GREY * exp2(u_s);
    if (y <= HYPER_SHOULDER_KNEE) {
        if (SF_SCENE_TONEMAP) {
            let shade = max(1.0 - y / HYPER_MID_GREY, 0.0);
            return y * (1.0 + SCENE_NIGHT_SHADOW * night * shade * shade);
        }
        return clamp(y, 0.0, 1.0);
    }
    let d = (y - HYPER_SHOULDER_KNEE) / (1.0 - HYPER_SHOULDER_KNEE);
    let rolled = HYPER_SHOULDER_KNEE + (1.0 - HYPER_SHOULDER_KNEE) * (1.0 - pow(1.0 + d / HYPER_SHOULDER_POWER, -HYPER_SHOULDER_POWER));
    return clamp(rolled, 0.0, 1.0);
}

// Expose the luminance once. Compress chroma on its
// original RGB ray toward the neutral at that luminance only as a channel
// approaches display white. The last part of the available gamut has a
// rational shoulder with unit slope on entry. A warm source stays warm
// instead of traversing yellow as its individual channels saturate.
fn cam_luminance_curve(rgb: vec3f, day: f32) -> vec3f {
    let c = max(rgb, vec3f(0.0));
    let y = dot(c, CAM_LW);
    let l = cam_hyper_curve_1d(y, day);
    var out_y = l;
    if (SF_SCENE_TONEMAP) {
        // Reserve room for saturated highlights before fitting the RGB ray.
        // Excess is constant along an exposure sweep and zero for neutrals.
        // The reserve fades both in shade and at the white point.
        let excess = max(max(c.r, max(c.g, c.b)) - y, 0.0) / max(y, 1e-10);
        out_y = l / (1.0 + SCENE_COLOR_RESERVE * excess * l * l * (1.0 - l));
    }
    let chroma = (c - vec3f(y)) * (out_y / max(y, 1e-10));
    let peak = max(chroma.x, max(chroma.y, chroma.z));
    let room = 1.0 - out_y;
    let knee = select(0.8, SCENE_GAMUT_KNEE, SF_SCENE_TONEMAP) * room;
    var scale = 1.0;
    if (peak > knee) {
        let width = room - knee;
        let excess = peak - knee;
        scale = (knee + width * excess / max(width + excess, 1e-10)) / peak;
    }
    return clamp(vec3f(out_y) + chroma * scale, vec3f(0.0), vec3f(1.0));
}

fn cam_daylight(sun_y: f32) -> f32 {
    let alt_deg = degrees(asin(clamp(sun_y, -1.0, 1.0)));
    let t = clamp((alt_deg + 9.0) / 11.0, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
