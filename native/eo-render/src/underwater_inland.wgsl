// Downwelling irradiance is the diffuse sky plus the transmitted solar
// beam projected on the flat water. As in the opaque pass, calibrated sky
// SH is already irradiance. Only an artistic light rig needs its class gain.
fn uw_inland_sky() -> vec3f {
    let physical = select(0., clamp(look.hemi_sky.w, 0., 1.), SF_PHYS_SKY);
    let gain = mix(look.ambient.w * look.env_class.w, 1., physical);
    return max(w_sh(vec3f(0., 1., 0.)) * gain + look.hemi_sky.xyz + look.ambient.xyz, vec3f(0.));
}

fn uw_inland_water() -> UwWater {
    let p = wp_mix(WP_POND, WP_LAKE, 0.57 * smoothstep(0.08, 0.85, wu.inland.z));
    return UwWater(p.a + p.b, p.bb, p.b, p.kd, wu.dive[3].xyz, wu.dive[4].xyz, wu.dive[5].xyz);
}

// The directional field is in sr^-1 per unit downwelling irradiance.
// Integrate the same extinction for the boundary and for the source.
// With no boundary a long horizontal path converges to the lake horizon,
// not its above-surface remote-sensing reflectance.
fn uw_inland_transport(w: UwWater, ed: vec3f, boundary: vec3f, mu: f32,
                       path: f32, depth: f32) -> vec3f {
    let ext = uw_profile_extinction(w.kd, w.c, wu.inland.z, path, mu);
    let end_depth = max(depth - mu * path, 0.);
    let rate = max(ext - w.kd * mu, vec3f(0.));
    let scatter = ed * uw_field(w, mu) * rate * uw_skylight_path(ext, w.kd, path, depth, end_depth);
    return boundary * exp(-ext * path) + scatter;
}

// Bound the analytic integration at ten diffuse optical depths, including
// when forward scatter preserves the contrast of a nearby receiver.
fn uw_inland_limit(w: UwWater) -> f32 {
    let k = min(w.kd, w.c);
    return 10. / max(min(k.r, min(k.g, k.b)), 0.001);
}

fn uw_inland_mirror(w: UwWater, ed: vec3f, bed: vec3f, mu: f32) -> vec3f {
    let depth = wu.inland.x - wu.inland.w;
    let path = min(depth / max(-mu, 1e-5), uw_inland_limit(w));
    return uw_inland_transport(w, ed, bed * exp(-w.kd * depth), min(mu, 0.), path, 0.);
}

// Meter the actual vertical field of view. A narrow horizontal shot sees
// the bed or its total internal reflection. A steep shot sees the sky
// through Snell's window. All readings are relative to the same grey card.
fn uw_inland_reading(w: UwWater, ray: vec3f, depth: f32, sky: vec3f) -> f32 {
    let bed = wu.inland_bed.rgb / WG_PI;
    let bed_depth = wu.inland.x - wu.inland.w;
    let limit = uw_inland_limit(w);
    var path = min((bed_depth - depth) / max(-ray.y, 1e-5), limit);
    var boundary = bed * exp(-w.kd * bed_depth);
    if ray.y > 0. {
        path = min(depth / ray.y, limit);
        let f = wo_fresnel(ray.y, 1. / WO_IOR);
        boundary = mix(sky, uw_inland_mirror(w, vec3f(1.), bed, -ray.y), f);
    }
    return lk_luma(uw_inland_transport(w, vec3f(1.), boundary, ray.y, path, depth));
}

fn uw_inland_meter(gain: f32) -> vec3f {
    let depth = wu.inland.x - wu.cam.y;
    if !UW_DEPTH_EXPOSURE || !UW_METER || depth <= 0. { return vec3f(1.); }
    let w = uw_inland_water();
    let sun = normalize(look.key_dir.xyz);
    let ed = uw_inland_sky() + uw_open_sun(sun) * max(sun.y, 0.);
    w_atmo_g = gain;
    let sky = w_atmo_dome(vec3f(0., 1., 0.)) * (WO_IOR * WO_IOR) / max(ed, vec3f(1e-6));
    let upper = uw_relative_near(vec2f(0., 2. / 3.));
    let lower = uw_relative_near(vec2f(0., -2. / 3.));
    let readings = vec3f(
        uw_inland_reading(w, normalize(upper), depth, sky),
        uw_inland_reading(w, wu.fwd.xyz, depth, sky),
        uw_inland_reading(w, normalize(lower), depth, sky));
    let meter = uw_irradiance_meter(readings, exp(-w.kd * depth));
    // Leave the in-air exposure in place while the waterline traverses
    // the central metering band, then adopt the submerged reading.
    let wet = smoothstep(0., max(0.5 * abs(upper.y - lower.y) * wu.inland_bed.w, 1e-5), depth);
    return exp(log(meter) * wet);
}

// The mapped lake is a flat opaque landmark. Its underside in the depth
// buffer is the interface itself, never the colour behind a refracted ray.
// The near plane can clip both that mesh and the much shallower real bed.
fn uw_inland_light(i: UwView, ray: vec3f, pixel_cone: f32, hit: f32,
                   start: f32, film: f32, foot: f32, dims: vec2f) -> vec4f {
    let level = wu.inland.x;
    let openness = wu.inland.z;
    let bed_depth = level - wu.inland.w;
    let depth = level - wu.cam.y;
    let water = uw_inland_water();
    let sun = normalize(look.key_dir.xyz);
    let entry = vec3f(wu.cam.x, level, wu.cam.z);
    let direct = uw_open_sun(sun) * sky_cloud_transmittance(entry) * w_shadow(entry, vec3f(0., 1., 0.));
    let ed = max(uw_inland_sky() + direct * max(sun.y, 0.), vec3f(0.));
    let bed = ed * wu.inland_bed.rgb / WG_PI;
    let limit = uw_inland_limit(water);
    let surface_at = depth / max(ray.y, 1e-6);
    let floor_at = (bed_depth - depth) / max(-ray.y, 1e-6);
    let surface = depth > 0. && ray.y > 1e-6 && surface_at < limit
        && (surface_at - hit) * ray.y < 0.002;
    // Reconstruct only the missing part inside the camera clip plane.
    // Outside it, use the actual rasterized terrain and submerged objects.
    let clipped_bed = ray.y < 0. && floor_at < length(i.to_near);
    var path = min(max(hit - start, 0.), limit);
    var boundary = vec3f(0.);
    if surface {
        path = surface_at;
        let p = wu.cam.xyz + ray * path;
        // The same four travelling bands and hour wrap as park_littoral.
        let span = 2.0 * pixel_cone * path / max(ray.y, 0.001);
        let wind = vec2f(look.sh[0].w, look.sh[1].w);
        let slope = lake_waves(p.xz, vec2f(span, 0.), vec2f(0., span),
                               skyu.wet.w, wind, openness, wu.inland.y);
        let n = normalize(vec3f(-slope.x, 1., -slope.y));
        let window = uw_window(ray, n, pixel_cone, 0.);
        // Beyond the critical angle the local bottom is reflected through
        // a second attenuating column, tending to the diffuse water field.
        boundary = uw_inland_mirror(water, ed, bed, reflect(ray, n).y);
        if window.w < 1. {
            let air = refract(ray, -window.xyz, WO_IOR);
            if dot(air, air) > 1e-6 {
                w_atmo_g = i.atmo_gain;
                let sky = uw_air_light(p, normalize(vec3f(air.x, max(air.y, 0.002), air.z)));
                boundary = mix(sky.scene * (WO_IOR * WO_IOR), boundary, window.w);
            }
        }
    } else if clipped_bed {
        path = max(floor_at - start, 0.);
        boundary = bed * exp(-water.kd * bed_depth);
    } else if hit - start < limit {
        let scene = textureLoad(w_scene, vec2i(i.clip.xy), 0).rgb;
        boundary = max(scene, vec3f(0.)) * exp(-water.kd * max(depth - ray.y * hit, 0.));
    }
    let light = uw_inland_transport(water, ed, boundary, ray.y, path, max(depth, 0.));
    let radiance = max(uw_finite3(light, ed * water.horizon), vec3f(0.));
    let shown = (radiance * (1. - film) + foot * ed / WG_PI) * i.exposure;
    if look.tone2.z > 0.5 && !finish_blender_camera() {
        return finish_camera(shown, i.clip);
    }
    return finish_color(shown, i.clip, dims);
}
