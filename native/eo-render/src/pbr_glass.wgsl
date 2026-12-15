// A parallel-sided dielectric in metres. The exit ray is parallel to -v.
// A zero-thickness sheet has no refraction offset and no absorption path.
fn pbr_slab(n: vec3f, v: vec3f, thickness: f32, ior: f32) -> vec4f {
    let ray = refract(-v, n, 1.0 / max(ior, 1.0));
    let path = thickness / max(-dot(ray, n), 1e-4);
    return vec4f(ray * path, path);
}

// KHR_materials_dispersion defines the Abbe number as 20 / dispersion.
// Split the resulting index difference equally around the green index.
fn pbr_dispersion_ior(ior: f32, dispersion: f32) -> vec2f {
    let half_span = 0.025 * max(ior - 1., 0.) * dispersion;
    return max(vec2f(ior - half_span, ior + half_span), vec2f(1.));
}

fn pbr_absorption(attenuation: vec4f, path: f32) -> vec3f {
    if (attenuation.w <= 0.0 || path <= 0.0) { return vec3f(1.0); }
    return pow(clamp(attenuation.rgb, vec3f(0.0), vec3f(1.0)), vec3f(path / attenuation.w));
}

// The undeviated and scattered lobes share an optical path.
struct PbrPath {
    offset: vec3f,
    attenuation: vec3f,
};

fn pbr_path(n: vec3f, v: vec3f, volume: Material) -> PbrPath {
    let optics = volume.emissive;
    if (!PBR_VOLUME || optics.z <= 0.) {
        return PbrPath(vec3f(0.), vec3f(1.));
    }
    let ray = pbr_slab(n, v, optics.z, optics.x);
    return PbrPath(ray.xyz, pbr_absorption(volume.base, ray.w));
}

// Fixed-function alpha blending transmits a scalar fraction of the live
// background. Restore its chroma using the reprojected previous radiance.
// At rest H = source + T * background, so the missing colour is
// (H - source) * (1 - live / T). Limit feedback on saturated filters
// to 15/16 and never subtract light if the reflected scene changed.
fn pbr_tint(through: vec3f, previous: vec3f, source: vec3f) -> vec4f {
    let dim = min(through.r, min(through.g, through.b));
    let peak = max(through.r, max(through.g, through.b));
    let live = max(dim, peak * 0.0625);
    let residual = max(through - live, vec3f(0.)) / max(through, vec3f(1e-5));
    return vec4f(source + max(previous - source, vec3f(0.)) * residual, live);
}

// Reproject into the previous resolved HDR frame. Reject cuts, foreground
// crossings, and pixels outside the active depth rect, including under DRS.
fn pbr_behind(p: vec3f, lod: f32) -> vec4f {
    let clip = look.ao_vp * vec4f(p, 1.0);
    if (clip.w <= 0.0) { return vec4f(0.0); }
    let uv = clip.xy * vec2f(0.5, -0.5) / clip.w + 0.5;
    let dims = sky_ao_z_dims();
    let edge = min(uv, 1.0 - uv) * vec2f(dims);
    if (min(edge.x, edge.y) <= exp2(lod)) { return vec4f(0.0); }
    let z = textureLoad(lk_ao_z, vec2i(uv * vec2f(dims)), 0).r;
    // surfaces_ao writes -1 for open sky, which lies behind every pane.
    if (z >= 0. && z <= dot(p - look.ao_cam.xyz, look.ao_fwd.xyz)) { return vec4f(0.0); }
    return vec4f(max(textureSampleLevel(sky_prev, lk_ao_samp, uv, lod).rgb, vec3f(0.0)), 1.0);
}

fn pbr_glass(world: vec3f, n: vec3f, v: vec3f, rough: f32, optics: vec4f, path: PbrPath,
             lit: vec3f, alpha: f32, specular: vec3f, tint: vec3f, f0: vec3f, scattered: vec4f) -> vec4f {
    let t = optics.y;
    if (!PBR_TRANSMISSION || t <= 0.0) { return vec4f(lit, alpha); }

    let grazing = pow(1.0 - saturate(dot(n, v)), 5.0);
    let transmitted = t * (1.0 - grazing) * (1.0 - saturate(f0));
    let through = transmitted * saturate(tint) * (1. - scattered.a) * path.attenuation;

    // Existing thin panes have already compensated their highlights for
    // blending. Work in premultiplied radiance, replacing their opacity once.
    var source = mix(lit * alpha, specular, t) + transmitted * scattered.rgb;
    var straight = dot(through, vec3f(0.2126, 0.7152, 0.0722));
    let solid = PBR_VOLUME && optics.z > 0.;
    let tinted = any(abs(through - straight) > vec3f(1e-4));
    // A valid resolved frame is available even with screen reflections off.
    // Neutral thin sheets always use the live framebuffer directly.
    if ((solid || tinted) && straight > 0.0 && frame.copy_step.z < 0.5 &&
        skyu.taa.y > 0. && look.ao_params.x > 0.5) {
        var weight = 0.;
        var lod = 0.;
        if (solid) {
            // Normal incidence on smooth parallel faces has no image shift.
            let shift = length(cross(path.offset, v));
            let pixel = 2.0 * skyu.cluster.z * distance(world, frame.cam_pos.xyz) / max(skyu.res.y, 1.0);
            weight = 0.5 * saturate(shift / max(pixel, 1e-6) + rough * rough);
            lod = min(rough * rough * 4.0, f32(textureNumLevels(sky_prev) - 1u));
        }
        let green = pbr_behind(world + path.offset, lod);
        if (green.a > 0.0) {
            var refracted = green.rgb;
            if (solid && PBR_DISPERSION && optics.w > 0.0) {
                let ior_rb = pbr_dispersion_ior(optics.x, optics.w);
                let red = pbr_behind(world + pbr_slab(n, v, optics.z, ior_rb.x).xyz, lod);
                let blue = pbr_behind(world + pbr_slab(n, v, optics.z, ior_rb.y).xyz, lod);
                if (red.a > 0.0 && blue.a > 0.0) {
                    refracted = vec3f(red.r, green.g, blue.b);
                }
            }
            let corrected = pbr_tint(through, refracted, source);
            straight = corrected.a * (1. - weight);
            source = mix(corrected.rgb, source + through * refracted, weight);
        }
    }
    let opacity = max(1.0 - straight, 1e-4);
    return vec4f(source / opacity, opacity);
}
