// Same base exposure adjustment for the meter and the image. A bright
// opening can hold back several stops. Recover at most one of them inside
// the lit shadow band, leaving the opening and true darkness alone.
fn cam_portal_shadows(tag: f32, held: f32, base_ev: f32) -> f32 {
    let portal_weight = smoothstep(0., 1., -tag - 1.);
    let lit_shadow = smoothstep(-7., -4., base_ev) * (1. - smoothstep(-4., 0., base_ev));
    return portal_weight * lit_shadow * clamp(held / 3., 0., 1.);
}

fn cam_recovery(tag: f32, held: f32, outdoor_held: f32, base_ev: f32, photo_weight: f32) -> f32 {
    let shade = 1. - smoothstep(CAM_SUNLIT_SHADE_EV.x, CAM_SUNLIT_SHADE_EV.y, base_ev);
// sf:PHOTOREAL+
    let ordinary = max(outdoor_held, 0.) * shade * (0.25 * smoothstep(-4., -1.6, base_ev));
// sf:PHOTOREAL-
    let ordinary = max(outdoor_held, 0.) * shade
        * mix(1., 0.45 * smoothstep(-4.4, -2., base_ev), clamp(photo_weight, 0., 1.));
// sf:end
    if (tag >= -1.) { return ordinary; }
    let open_weight = 1. - smoothstep(0., 1., -tag - 1.);
    return open_weight * ordinary + cam_portal_shadows(tag, held, base_ev);
}
